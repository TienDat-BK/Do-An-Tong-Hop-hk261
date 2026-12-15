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
    load_edit_mask,
    load_image,
)
from .model import set_trainable_blocks
from .runtime import (
    IMAGE_STREAMS,
    encode,
    get_image_sizes,
    load_denoiser,
    load_models,
    read_config,
    resolve_device,
    restore_training_weights,
    save_training_weights,
    set_image_sizes,
    validate_image_size,
)


def flow_loss(model, batch):
    loss, _ = training_losses(model, batch)
    return loss


def training_losses(model, batch, *, use_attention_loss=False):
    inputs = (batch["noisy"], batch["timestep"], batch["person"], batch["garment"])
    attention_loss = None
    if use_attention_loss:
        prediction, garment_share = model(*inputs, training_attention_loss=True)
        outside = 1.0 - batch["edit_mask"].flatten(2)
        penalty = garment_share * outside
        if "edit_mask_valid" in batch:
            valid = batch["edit_mask_valid"]
            attention_loss = (penalty.mean(dim=(1, 2)) * valid).sum() / valid.sum().clamp_min(1)
        else:
            attention_loss = penalty.mean()
    else:
        prediction = model(*inputs)
    flow_mse = F.mse_loss(prediction.float(), batch["flow_target"].float())
    return flow_mse, attention_loss


def prepare_latent_dataset(data, vae, device):
    paths_by_size = {}
    for item in data.items:
        for field in FIELDS:
            paths_by_size.setdefault(data.image_sizes[field], {}).setdefault(item[field], None)

    latent_banks = {}
    path_indices = {}
    for size, paths in paths_by_size.items():
        for index, path in enumerate(paths):
            latent = encode(vae, load_image(path, *size).unsqueeze(0), device)[0].cpu()
            if index == 0:
                latent_banks[size] = torch.empty((len(paths), *latent.shape), dtype=latent.dtype)
            latent_banks[size][index].copy_(latent)
            path_indices[size, path] = (size, index)

    rows = [tuple(path_indices[data.image_sizes[field], item[field]] for field in FIELDS) for item in data.items]
    edit_masks = None
    if "edit_mask" in data.items[0]:
        target_size = data.image_sizes["target"]
        target_grid = latent_banks[target_size].shape[-2:]
        edit_masks = torch.stack([
            F.adaptive_avg_pool2d(load_edit_mask(item["edit_mask"], *target_size), target_grid)
            for item in data.items
        ])
    return LatentTryOnDataset(latent_banks, rows, edit_masks), len(path_indices)


def save_loss_plot(path, start_step, losses, *, loss_label):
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
    axes.set(xlabel="Training step", ylabel=loss_label, title="VTON training loss")
    axes.xaxis.get_major_locator().set_params(integer=True)
    axes.grid(alpha=0.25)
    axes.legend()
    pending = path.with_suffix(".tmp.png")
    figure.savefig(pending, dpi=160)
    pending.replace(path)


def train(config, manifest, output, device, max_steps, limit=None, progress="auto", initial_checkpoint=None,
          *, latent_cache=None):
    if max_steps < 1 or (limit is not None and limit < 1):
        raise ValueError("max_steps and limit must be positive.")
    if config["num_timesteps"] < 2 or config["flow_shift"] <= 0:
        raise ValueError("num_timesteps must be at least 2 and flow_shift must be positive.")
    if config["log_every"] < 1 or config["save_every"] < 1:
        raise ValueError("log_every and save_every must be positive.")
    if config["batch_size"] < 1:
        raise ValueError("batch_size must be positive.")
    attention_loss_weight = None
    if config.get("training_attention_loss", False):
        attention_loss_weight = config.get("attention_loss_weight", 1.0)
        if not math.isfinite(attention_loss_weight) or attention_loss_weight < 0:
            raise ValueError("attention_loss_weight must be finite and non-negative.")
    start_step = initial_checkpoint["step"] if initial_checkpoint is not None else 0
    end_step = start_step + max_steps
    torch.manual_seed(config["seed"] + start_step)
    sizes = get_image_sizes(config)
    cuda = device.type == "cuda"
    workers = 1 if config.get("num_workers", 1) > 0 else 0
    if latent_cache is None:
        data = TryOnDataset(
            manifest, *sizes["noisy"], limit=limit, person_size=sizes["person"], garment_size=sizes["garment"],
            require_edit_mask=attention_loss_weight is not None,
        )
        model, vae = load_models(config, device)
        prepare_started = perf_counter()
        latents, num_images = prepare_latent_dataset(data, vae, device)
        del vae
        elapsed = perf_counter() - prepare_started
        print(f"Encoded {num_images} unique image/size pairs for {len(latents)} examples in {elapsed:.2f} s.", flush=True)
    else:
        from .latent_cache import load_latent_cache

        prepare_started = perf_counter()
        latents = load_latent_cache(
            latent_cache, config, manifest=manifest, limit=limit, require_edit_mask=attention_loss_weight is not None,
        )
        elapsed = perf_counter() - prepare_started
        print(f"Loaded {len(latents)} examples from latent cache in {elapsed:.2f} s: {latent_cache}", flush=True)
        if "edit_mask_valid" in latents.tensors:
            empty_masks = len(latents) - latents.tensors["edit_mask_valid"].sum().item()
            if empty_masks:
                print(f"Skipping attention loss for {empty_masks} examples with empty edit masks.", flush=True)
        model = load_denoiser(config, device)
        if latents.tensors["target"].shape[1] != model.patch_embed.proj.in_channels:
            raise ValueError("Latent cache channel count does not match the denoiser.")
    print(
        f"Full batch size: {config['batch_size']}. "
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
    if attention_loss_weight is not None:
        print(f"Attention localization loss weight: {attention_loss_weight:g}.", flush=True)
    print(
        f"Backbone dtype: {model.patch_embed.proj.weight.dtype}. "
        f"Trainable dtype: {trainable[0].dtype}. AMP: {'fp16' if cuda else 'off'}. "
        f"Mix-FFN compile: {compile_blocks}. Non-blocking uploads: {cuda}. "
        f"Gradient checkpointing: {model.gradient_checkpointing}.",
        flush=True,
    )

    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    updates = 0
    losses = []
    flow_losses = []
    attention_losses = []
    output = Path(output)
    plots = [(output / "loss.png", losses, "Flow MSE")]
    if attention_loss_weight is not None:
        plots = [
            (output / "loss.png", losses, "Flow MSE + weighted attention loss"),
            (output / "flow_loss.png", flow_losses, "Flow MSE"),
            (output / "attention_loss.png", attention_losses, "Attention loss (before weighting)"),
        ]
    first_step_seconds = 0.0
    later_step_seconds = 0.0
    show_bar = progress == "bar" or (progress == "auto" and sys.stderr.isatty())
    columns, rows = get_terminal_size(fallback=(100, 24))
    # Keep both losses ahead of the progress bar and timing fields on narrow terminals.
    attention_bar_format = "{n_fmt}/{total_fmt}{postfix} |{bar}| [{elapsed}<{remaining}, {rate_fmt}]"
    with tqdm(
        total=max_steps, desc="Training", unit="step", ncols=columns, nrows=max(rows, 2), disable=not show_bar,
        bar_format=attention_bar_format if attention_loss_weight is not None else None,
    ) as bar:
        step_started = perf_counter()
        for local_step, batch in enumerate(loader, start=1):
            step = start_step + local_step
            batch = {key: value.to(device, non_blocking=cuda) for key, value in batch.items()}
            if local_step == 1:
                shapes = {stream: tuple(batch[stream].shape) for stream in IMAGE_STREAMS}
                tokens_per_sample = sum(shape[-2] * shape[-1] for shape in shapes.values())
                details = ", ".join(f"{stream} {shape}" for stream, shape in shapes.items())
                bar.write(f"Latents: {details}. Joint tokens per sample: {tokens_per_sample}.")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=cuda):
                flow_mse, attention_loss = training_losses(
                    model, batch, use_attention_loss=attention_loss_weight is not None
                )
                loss = flow_mse if attention_loss is None else flow_mse + attention_loss_weight * attention_loss
            if attention_loss is None:
                loss_value = loss.item()
            else:
                loss_value, flow_value, attention_value = torch.stack(
                    (loss.detach(), flow_mse.detach(), attention_loss.detach())
                ).tolist()
                flow_losses.append(flow_value)
                attention_losses.append(attention_value)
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
            if show_bar or local_step == 1 or step % config["log_every"] == 0 or step == end_step:
                metrics = {"loss": f"{loss_value:.5f}"}
                if attention_loss is not None:
                    metrics["attention_loss"] = f"{attention_losses[-1]:.5f}"
                if show_bar:
                    bar.set_postfix(metrics, refresh=False)
                else:
                    values = " ".join(f"{key}={value}" for key, value in metrics.items())
                    print(f"step {step}/{end_step} {values}", flush=True)
            elapsed = perf_counter() - step_started
            if local_step == 1:
                first_step_seconds = elapsed
            else:
                later_step_seconds += elapsed
            if updates and (step % config["save_every"] == 0 or step == end_step):
                save_training_weights(output / "latest.pt", model, config, step)
                for path, values, label in plots:
                    save_loss_plot(path, start_step, values, loss_label=label)
                bar.write(f"Saved checkpoint and loss plots at step {step} to {output}.")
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


def parse_image_size(value):
    try:
        width, height = map(int, value.lower().split("x"))
        validate_image_size({"height": height, "width": width})
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected WIDTHxHEIGHT with positive multiples of 32.") from error
    return height, width


def main(*, disable_stream_embedding=False):
    parser = argparse.ArgumentParser(description=__doc__)
    init = parser.add_mutually_exclusive_group(required=True)
    init.add_argument("--config", type=Path)
    init.add_argument(
        "--init-from", type=Path, help="Continue from saved VTON weights and config with a fresh optimizer"
    )
    parser.add_argument("--manifest", type=Path, help="Image manifest, or an optional check against --latent-cache")
    parser.add_argument("--latent-cache", type=Path, help="HDF5 cache created by precompute_cache")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, help="Number of steps to run in this invocation")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, help="Override the batch size in the config or checkpoint")
    for stream in IMAGE_STREAMS:
        parser.add_argument(f"--{stream}-size", type=parse_image_size, metavar="WIDTHxHEIGHT",
                            help=f"Override the {stream} image size in the config or checkpoint")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--no-compile", action="store_true", help="Train without torch.compile")
    parser.add_argument(
        "--gradient-checkpointing", action=argparse.BooleanOptionalAction,
        help="Override gradient checkpointing from the config or checkpoint",
    )
    parser.add_argument(
        "--attention-loss", action=argparse.BooleanOptionalAction,
        help="Train with garment attention localization using masks from the image manifest or latent cache",
    )
    parser.add_argument("--attention-loss-weight", type=float, help="Localization loss multiplier (default: 1.0)")
    parser.add_argument("--progress", choices=("auto", "bar", "log"), default="auto",
                        help="Use a terminal progress bar or periodic text logs (default: auto)")
    parser.add_argument("--native-checkpoint", type=Path, help="Optional local NVlabs SANA 0.6B .pth")
    args = parser.parse_args()
    if args.manifest is None and args.latent_cache is None:
        parser.error("Provide --manifest or --latent-cache.")

    initial_checkpoint = None
    if args.init_from:
        initial_checkpoint = torch.load(args.init_from, map_location="cpu", weights_only=True)
        config = dict(initial_checkpoint["config"])
    else:
        config = read_config(args.config)
    if disable_stream_embedding:
        config["use_stream_embedding"] = False
    sizes = get_image_sizes(config)
    for stream in IMAGE_STREAMS:
        override = getattr(args, f"{stream}_size")
        if override is not None:
            sizes[stream] = override
    set_image_sizes(config, sizes)
    if args.no_compile:
        config["compile"] = False
    if args.gradient_checkpointing is not None:
        config["gradient_checkpointing"] = args.gradient_checkpointing
    if args.attention_loss is not None:
        config["training_attention_loss"] = args.attention_loss
    if args.attention_loss_weight is not None:
        config["attention_loss_weight"] = args.attention_loss_weight
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.native_checkpoint:
        config["native_checkpoint"] = str(args.native_checkpoint.resolve())
    steps = config["max_steps"] if args.max_steps is None else args.max_steps
    train(config, args.manifest, args.output, resolve_device(args.device), steps, args.limit,
          args.progress, initial_checkpoint, latent_cache=args.latent_cache)


if __name__ == "__main__":
    main()
