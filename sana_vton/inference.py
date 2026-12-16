"""Generate a try-on image from a person photo and a garment reference."""

import argparse
from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler
from PIL import Image

from .dataset import load_image
from .runtime import decode, encode, get_image_sizes, load_models, resolve_device, restore_training_weights


@torch.inference_mode()
def sample_latents(model, person, garment, steps, seed, num_timesteps, flow_shift, *, noisy_grid=None):
    if steps < 1:
        raise ValueError("steps must be positive.")
    scheduler = DPMSolverMultistepScheduler(
        num_train_timesteps=num_timesteps,
        algorithm_type="dpmsolver++",
        prediction_type="flow_prediction",
        use_flow_sigmas=True,
        flow_shift=flow_shift,
    )
    scheduler.set_timesteps(steps, device=person.device)
    generator = torch.Generator(device=person.device).manual_seed(seed)
    shape = person.shape if noisy_grid is None else (*person.shape[:2], *noisy_grid)
    latent = torch.randn(shape, device=person.device, dtype=person.dtype, generator=generator)
    for timestep in scheduler.timesteps:
        velocity = model(latent, timestep.expand(latent.shape[0]), person, garment)
        latent = scheduler.step(velocity.to(latent.dtype), timestep, latent).prev_sample
    return latent


def load_inference_model(checkpoint, device, native_checkpoint=None):
    trained = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = trained["config"]
    if native_checkpoint:
        config["native_checkpoint"] = str(native_checkpoint.resolve())
    model, vae = load_models(config, device)
    restore_training_weights(model, trained["weights"])
    model.eval()
    return model, vae, config


def decode_image(vae, latent):
    pixels = decode(vae, latent)[0].add(1).mul(127.5).clamp(0, 255).round()
    return Image.fromarray(pixels.to(torch.uint8).permute(1, 2, 0).cpu().numpy())


def generate_tryon(model, vae, config, person_path, garment_path, *, steps, seed, device):
    sizes = get_image_sizes(config)
    person = encode(vae, load_image(person_path, *sizes["person"])[None], device)
    garment = encode(vae, load_image(garment_path, *sizes["garment"])[None], device)
    noisy_grid = tuple(size // vae.spatial_compression_ratio for size in sizes["noisy"])
    flow_shift = config.get("inference_flow_shift", config["flow_shift"])
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        latent = sample_latents(
            model, person, garment, steps, seed, config["num_timesteps"], flow_shift, noisy_grid=noisy_grid
        )
    return decode_image(vae, latent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--person", type=Path, required=True)
    parser.add_argument("--garment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--native-checkpoint", type=Path, help="Override the original NVlabs .pth path")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, vae, config = load_inference_model(args.checkpoint, device, args.native_checkpoint)
    image = generate_tryon(
        model, vae, config, args.person, args.garment, steps=args.steps, seed=args.seed, device=device,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
