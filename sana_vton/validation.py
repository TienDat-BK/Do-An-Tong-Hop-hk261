"""Evaluate a fixed held-out cache and generate try-on previews during training."""

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from .dataset import make_flow_inputs
from .inference import decode_image, sample_latents
from .latent_cache import load_latent_cache
from .runtime import load_vae


class TryOnValidation:
    def __init__(self, cache, config, device, inference_steps):
        self.config = config
        self.device = device
        self.inference_steps = inference_steps
        self.data = load_latent_cache(cache, config, require_edit_mask=True)
        self.mask_count = int(self.data.tensors["edit_mask_valid"].sum().item())
        if not self.mask_count:
            raise ValueError("The validation cache must contain at least one nonempty edit mask.")
        self.vae = None
        generator = torch.Generator().manual_seed(config["seed"])
        targets = self.data.tensors["target"]
        self.flow_inputs = [
            make_flow_inputs(targets, config["num_timesteps"], config["flow_shift"], generator=generator)
            for _ in range(4)
        ]

    @torch.inference_mode()
    def run(self, model, output, step):
        was_training = model.training
        model.eval()
        device, config = self.device, self.config
        cuda = device.type == "cuda"
        # Avoid tracing a new graph for eval mode, batch size 1 and the sampler.
        set_stance = getattr(torch.compiler, "set_stance", None)
        eager = set_stance("force_eager") if set_stance is not None else nullcontext()
        flow_sum = torch.zeros((), device=device)
        attention_sum = torch.zeros_like(flow_sum)
        attention_mse_sum = torch.zeros_like(flow_sum)
        sample_sum = torch.zeros_like(flow_sum)
        samples = []
        try:
            with eager, torch.autocast(device.type, dtype=torch.float16, enabled=cuda):
                for index, item in enumerate(self.data):
                    person, garment, target = (item[key].unsqueeze(0).to(device) for key in ("person", "garment", "target"))
                    valid = bool(item["edit_mask_valid"])
                    if valid:
                        outside = 1.0 - item["edit_mask"].flatten(1).to(device)
                    for noisy, timestep, flow_target in self.flow_inputs:
                        inputs = (noisy[index:index + 1].to(device), timestep[index:index + 1].to(device), person, garment)
                        if valid:
                            prediction, share = model(*inputs, training_attention_loss=True)
                            attention_sum += (share * outside).mean()
                            attention_mse_sum += (share.square() * outside).mean()
                        else:
                            prediction = model(*inputs)
                        flow_sum += F.mse_loss(prediction.float(), flow_target[index:index + 1].to(device))
                    sample = sample_latents(
                        model, person, garment, self.inference_steps, config["seed"] + index,
                        config["num_timesteps"], config.get("inference_flow_shift", config["flow_shift"]),
                        noisy_grid=target.shape[-2:],
                    )
                    sample_sum += F.mse_loss(sample.float(), target)
                    samples.append(sample.cpu())

            losses = torch.stack((
                flow_sum / (len(self.data) * len(self.flow_inputs)),
                attention_sum / (self.mask_count * len(self.flow_inputs)),
                attention_mse_sum / (self.mask_count * len(self.flow_inputs)),
                sample_sum / len(self.data),
            ))
            if not losses.isfinite().all().item():
                raise FloatingPointError(f"Non-finite validation metrics at step {step}.")
            self.save_samples(samples, Path(output) / "validation" / f"step_{step:06d}")
            flow_mse, attention_loss, attention_mse, sample_latent_mse = losses.tolist()
            return {
                "step": step, "flow_mse": flow_mse, "attention_loss": attention_loss,
                "attention_mse": attention_mse, "sample_latent_mse": sample_latent_mse,
            }
        finally:
            model.train(was_training)

    def save_samples(self, samples, directory):
        if self.vae is None:
            with torch.random.fork_rng(devices=[]):
                self.vae = load_vae(self.config, torch.device("cpu"))
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as staging:
            staging = Path(staging)
            try:
                self.vae.to(self.device)
                for index, latent in enumerate(samples, start=1):
                    decode_image(self.vae, latent.to(self.device)).save(staging / f"{index:02d}.png")
            finally:
                self.vae.to("cpu")
            for image in staging.iterdir():
                image.replace(directory / image.name)
