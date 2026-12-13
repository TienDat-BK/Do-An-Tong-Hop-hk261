"""Fine-tune the SANA VTON denoiser using flow matching."""

import argparse
import math
import sys
from functools import partial
from pathlib import Path
from shutil import get_terminal_size
from time import perf_counter

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .dataset import (
    FIELDS,
    FullBatchSampler,
    LatentTryOnDataset,
    TryOnDataset,
    collate_flow_batch,
    load_image,
)
from .model import set_trainable_blocks
from .runtime import (
    encode,
    load_models,
    read_config,
    resolve_device,
    restore_training_weights,
    save_training_weights,
    validate_image_size,
)


def flow_loss(model, batch):
    prediction = model(batch["noisy"], batch["timestep"], batch["person"], batch["garment"])
    return F.mse_loss(prediction.float(), batch["flow_target"].float())


def prepare_latent_dataset(data, vae, device):
    paths = list(dict.fromkeys(item[field] for item in data.items for field in FIELDS))
    path_indices = {path: index for index, path in enumerate(paths)}
    buffer = None
    for index, path in enumerate(paths):
        pixels = load_image(path, data.height, data.width).unsqueeze(0)
        latent = encode(vae, pixels, device)[0].cpu()
        if buffer is None:
            buffer = torch.empty((len(paths), *latent.shape), dtype=latent.dtype)
        buffer[index].copy_(latent)
    rows = [tuple(path_indices[item[field]] for field in FIELDS) for item in data.items]
    return LatentTryOnDataset(buffer, rows), len(paths)


def save_loss_plot(path, start_step, losses):
    steps = np.arange(start_step + 1, start_step + len(losses) + 1)
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    axes.plot(steps, losses, color="#4477AA", alpha=0.65, marker="o" if len(losses) == 1 else None,
              label="Per-step loss")
    window = 20
    if len(losses) >= window:
        smoothed = np.convolve(losses, np.ones(window) / window, mode="valid")
        axes.plot(steps[window - 1:], smoothed, color="#AA3377", linewidth=2, label="20-step mean")
    axes.set(xlabel="Training step", ylabel="Flow MSE", title="VTON training loss")
    axes.xaxis.get_major_locator().set_params(integer=True)
    axes.grid(alpha=0.25)
    axes.legend()
    pending = path.with_suffix(".tmp.png")
    figure.savefig(pending, dpi=160)
    pending.replace(path)


def train(config, manifest, output, device, max_steps, limit=None, progress="auto", initial_checkpoint=None):
    if max_steps < 1 or (limit is not None and limit < 1):
        raise ValueError("max_steps and limit must be positive.")
    if config["num_timesteps"] < 2 or config["flow_shift"] <= 0:
        raise ValueError("num_timesteps must be at least 2 and flow_shift must be positive.")
    if config["log_every"] < 1 or config["save_every"] < 1:
        raise ValueError("log_every and save_every must be positive.")
    if config["batch_size"] < 1:
        raise ValueError("batch_size must be positive.")
    start_step = initial_checkpoint["step"] if initial_checkpoint is not None else 0
    end_step = start_step + max_steps
    torch.manual_seed(config["seed"] + start_step)
    data = TryOnDataset(manifest, config["height"], config["width"], limit=limit)
    cuda = device.type == "cuda"
    workers = 1 if config.get("num_workers", 1) > 0 else 0
    model, vae = load_models(config, device)
    encode_started = perf_counter()
    latents, num_images = prepare_latent_dataset(data, vae, device)
    del vae
    print(
        f"Encoded {num_images} unique images for {len(latents)} examples in "
        f"{perf_counter() - encode_started:.2f} s. Full batch size: {config['batch_size']}. "
        f"Noise workers: {workers}. Prefetch: {2 if workers else 0}.", flush=True
    )
    seed = config["seed"] + start_step
    sampler = FullBatchSampler(
        len(latents), config["batch_size"], max_steps, torch.Generator().manual_seed(seed)
    )
    loader = DataLoader(
        latents, batch_sampler=sampler, num_workers=workers, pin_memory=cuda,
        persistent_workers=bool(workers), prefetch_factor=2 if workers else None,
        multiprocessing_context="spawn" if workers else None, generator=torch.Generator().manual_seed(seed),
        collate_fn=partial(
            collate_flow_batch, num_timesteps=config["num_timesteps"], flow_shift=config["flow_shift"]
        ),
    )
    model.train()
    model.gradient_checkpointing = config["gradient_checkpointing"]
    if "attention_lora" not in config:
        set_trainable_blocks(model, config["train_last_blocks"])
    if initial_checkpoint is not None:
        restore_training_weights(model, initial_checkpoint["weights"])
        print(f"Loaded weights at step {start_step}. Training through step {end_step} with a new optimizer.", flush=True)
    compile_blocks = cuda and config.get("compile", False)
    if compile_blocks:
        # Compile each shared-shape Mix-FFN. Keep attention eager for stable FP16 gradients.
        for block in model.blocks:
            block.ff.compile(dynamic=False)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config["learning_rate"])
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=cuda)
    print(f"Trainable parameters: {sum(parameter.numel() for parameter in trainable):,}", flush=True)
    print(
        f"Backbone dtype: {model.patch_embed.proj.weight.dtype}. "
        f"Trainable dtype: {trainable[0].dtype}. AMP: {'fp16' if cuda else 'off'}. "
        f"Mix-FFN compile: {compile_blocks}. Non-blocking uploads: {cuda}.",
        flush=True,
    )

    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    updates = 0
    losses = []
    first_step_seconds = 0.0
    later_step_seconds = 0.0
    show_bar = progress == "bar" or (progress == "auto" and sys.stderr.isatty())
    columns, rows = get_terminal_size(fallback=(100, 24))
    with tqdm(
        total=max_steps, desc="Training", unit="step", ncols=columns, nrows=max(rows, 2), disable=not show_bar
    ) as bar:
        step_started = perf_counter()
        for local_step, batch in enumerate(loader, start=1):
            step = start_step + local_step
            batch = {key: value.to(device, non_blocking=cuda) for key, value in batch.items()}
            if local_step == 1:
                shape = tuple(batch["noisy"].shape)
                bar.write(f"Latent per stream: {shape}. Joint tokens per sample: {3 * shape[-2] * shape[-1]}.")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=cuda):
                loss = flow_loss(model, batch)
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"Non-finite loss at step {step}.")
            losses.append(loss_value)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, config["gradient_clip"])
            if not scaler.is_enabled() and not torch.isfinite(grad_norm).item():
                raise FloatingPointError(f"Non-finite gradient norm at step {step}.")
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                updates += 1
            else:
                bar.write(f"step {step}: AMP skipped the update after gradient overflow.")
            if show_bar:
                bar.set_postfix(loss=f"{loss_value:.5f}", refresh=False)
            elif local_step == 1 or step % config["log_every"] == 0 or step == end_step:
                print(f"step {step}/{end_step} loss={loss_value:.5f}", flush=True)
            elapsed = perf_counter() - step_started
            if local_step == 1:
                first_step_seconds = elapsed
            else:
                later_step_seconds += elapsed
            if updates and (step % config["save_every"] == 0 or step == end_step):
                save_training_weights(Path(output) / "latest.pt", model, config, step)
            bar.update()
            step_started = perf_counter()
    if not updates:
        raise FloatingPointError("AMP skipped all parameter updates.")
    print(f"First step: {first_step_seconds:.3f} s.", flush=True)
    if max_steps > 1:
        print(f"Mean after first step: {later_step_seconds / (max_steps - 1):.3f} s/step.", flush=True)
    if cuda:
        memory_mib = torch.cuda.max_memory_allocated(device) / 2**20
        print(f"Peak CUDA allocation: {memory_mib:.0f} MiB.", flush=True)
    plot_path = Path(output) / "loss.png"
    save_loss_plot(plot_path, start_step, losses)
    print(f"Saved training loss plot: {plot_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    init = parser.add_mutually_exclusive_group(required=True)
    init.add_argument("--config", type=Path)
    init.add_argument(
        "--init-from", type=Path, help="Continue from saved VTON weights and config with a fresh optimizer"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, help="Number of steps to run in this invocation")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, help="Override the batch size in the config or checkpoint")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--no-compile", action="store_true", help="Train without torch.compile")
    parser.add_argument("--progress", choices=("auto", "bar", "log"), default="auto",
                        help="Use a terminal progress bar or periodic text logs (default: auto)")
    parser.add_argument("--native-checkpoint", type=Path, help="Optional local NVlabs SANA 0.6B .pth")
    args = parser.parse_args()

    initial_checkpoint = None
    if args.init_from:
        initial_checkpoint = torch.load(args.init_from, map_location="cpu", weights_only=True)
        config = dict(initial_checkpoint["config"])
        validate_image_size(config)
    else:
        config = read_config(args.config)
    if args.no_compile:
        config["compile"] = False
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.native_checkpoint:
        config["native_checkpoint"] = str(args.native_checkpoint.resolve())
    steps = config["max_steps"] if args.max_steps is None else args.max_steps
    train(config, args.manifest, args.output, resolve_device(args.device), steps, args.limit,
          args.progress, initial_checkpoint)


if __name__ == "__main__":
    main()
