"""Fine-tune the SANA VTON denoiser using flow matching."""

import argparse
import csv
import math
import sys
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from shutil import get_terminal_size
from time import perf_counter

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from torch._functorch import config as functorch_config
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
from .model import (
    LORA_SCOPES,
    add_denoiser_projection_lora,
    add_depthwise_lora,
    set_trainable_attention,
    set_trainable_blocks,
)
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

COMPILE_MODES = ("default", "reduce-overhead", "max-autotune-no-cudagraphs", "max-autotune")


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


def save_loss_plot(path, steps, losses, *, loss_label, validation=False, validation_points=()):
    steps = np.asarray(steps)
    losses = np.asarray(losses, dtype=float)
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    show_markers = validation or len(losses) == 1 or np.isnan(losses).any()
    axes.plot(steps, losses, color="#4477AA", alpha=0.65, marker="o" if show_markers else None, markersize=3,
              label="Validation loss" if validation else "Per-step loss")
    window = 20
    if not validation and len(losses) >= window:
        smoothed = np.convolve(losses, np.ones(window) / window, mode="valid")
        if np.isfinite(smoothed).any():
            axes.plot(steps[window - 1:], smoothed, color="#AA3377", linewidth=2, label="20-step mean")
    if validation_points:
        validation_steps, validation_losses = zip(*validation_points, strict=True)
        axes.plot(validation_steps, validation_losses, color="#00784E", marker="D", markersize=5,
                  linewidth=1.8, label="Validation", zorder=4)
    axes.set(xlabel="Training step", ylabel=loss_label,
             title="VTON validation loss" if validation else "VTON training loss")
    axes.xaxis.get_major_locator().set_params(integer=True)
    axes.grid(alpha=0.25)
    axes.legend()
    pending = path.with_suffix(".tmp.png")
    figure.savefig(pending, dpi=160)
    pending.replace(path)


def save_loss_history(output, history, *, show_attention_loss, validation_history=()):
    csv_path = output / "loss_history.csv"
    pending = csv_path.with_suffix(".tmp.csv")
    with pending.open("w", newline="", encoding="utf-8") as stream:
        fields = ("step", "loss", "flow_loss", "attention_loss", "attention_loss_weight")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)
    pending.replace(csv_path)

    steps = [row["step"] for row in history]
    total_label = "Total loss" if any(row["attention_loss"] is not None for row in history) else "Flow MSE"
    weights_by_step = {row["step"]: row["attention_loss_weight"] for row in history}
    validation_total = [
        (row["step"], row["flow_mse"] + (weights_by_step[row["step"]] or 0.0) * row["attention_loss"])
        for row in validation_history if row["step"] in weights_by_step
    ]
    save_loss_plot(output / "loss.png", steps, [row["loss"] for row in history],
                   loss_label=total_label, validation_points=validation_total)
    if show_attention_loss:
        save_loss_plot(output / "flow_loss.png", steps, [row["flow_loss"] for row in history],
                       loss_label="Flow MSE",
                       validation_points=[(row["step"], row["flow_mse"]) for row in validation_history])
        save_loss_plot(output / "attention_loss.png", steps, [row["attention_loss"] for row in history],
                       loss_label="Attention loss (before weighting)",
                       validation_points=[(row["step"], row["attention_loss"]) for row in validation_history])


def save_validation_history(output, history):
    path = output / "validation_history.csv"
    pending = path.with_suffix(".tmp.csv")
    with pending.open("w", newline="", encoding="utf-8") as stream:
        fields = ("step", "flow_mse", "attention_loss", "attention_mse", "sample_latent_mse")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)
    pending.replace(path)
    steps = [row["step"] for row in history]
    save_loss_plot(output / "validation_flow_mse.png", steps, [row["flow_mse"] for row in history],
                   loss_label="Flow MSE", validation=True)
    save_loss_plot(output / "validation_attention_loss.png", steps, [row["attention_loss"] for row in history],
                   loss_label="Attention localization loss", validation=True)


def train(config, manifest, output, device, max_steps, limit=None, progress="auto", initial_checkpoint=None,
          *, latent_cache=None, timing_warmup_steps=None, validation_cache=None, validate_every=200,
          validation_inference_steps=20):
    if max_steps < 1 or (limit is not None and limit < 1):
        raise ValueError("max_steps and limit must be positive.")
    if timing_warmup_steps is not None and not 0 <= timing_warmup_steps < max_steps:
        raise ValueError("timing_warmup_steps must be non-negative and less than max_steps.")
    if config["num_timesteps"] < 2 or config["flow_shift"] <= 0:
        raise ValueError("num_timesteps must be at least 2 and flow_shift must be positive.")
    if config["log_every"] < 1 or config["save_every"] < 1:
        raise ValueError("log_every and save_every must be positive.")
    if config["batch_size"] < 1:
        raise ValueError("batch_size must be positive.")
    learning_rate = config["learning_rate"]
    if not math.isfinite(learning_rate) or learning_rate < 0:
        raise ValueError("learning_rate must be finite and non-negative.")
    attention_loss_weight = None
    if config.get("training_attention_loss", False):
        attention_loss_weight = config.get("attention_loss_weight", 1.0)
        if not math.isfinite(attention_loss_weight) or attention_loss_weight < 0:
            raise ValueError("attention_loss_weight must be finite and non-negative.")
    start_step = initial_checkpoint["step"] if initial_checkpoint is not None else 0
    end_step = start_step + max_steps
    loss_history = list(initial_checkpoint.get("loss_history", ())) if initial_checkpoint is not None else []
    validation_history = list(initial_checkpoint.get("validation_history", ())) if initial_checkpoint is not None else []
    if loss_history:
        print(f"Loaded loss history through step {loss_history[-1]['step']}.", flush=True)
    elif start_step:
        print(f"Checkpoint has no loss history. Recording loss from step {start_step + 1}.", flush=True)
    if validation_history:
        print(f"Loaded validation history through step {validation_history[-1]['step']}.", flush=True)
    torch.manual_seed(config["seed"] + start_step)
    sizes = get_image_sizes(config)
    validation = None
    if validation_cache is not None:
        from .validation import TryOnValidation

        if validate_every < 1 or validation_inference_steps < 1:
            raise ValueError("Validation interval and inference step count must be positive.")
        if latent_cache is not None and Path(validation_cache).samefile(latent_cache):
            raise ValueError("Use a held-out validation cache distinct from the training cache.")
        validation = TryOnValidation(validation_cache, config, device, validation_inference_steps)
        print(
            f"Validation: {len(validation.data)} examples, {validation.mask_count} valid masks, "
            f"every {validate_every} training steps, {validation_inference_steps} inference steps.",
            flush=True,
        )
    cuda = device.type == "cuda"
    compile_scope = config.get("compile_scope", "mix-ffn") if cuda and config.get("compile", False) else None
    if compile_scope not in (None, "mix-ffn", "model"):
        raise ValueError("compile_scope must be 'mix-ffn' or 'model'.")
    compile_mode = config.get("compile_mode", "default")
    if compile_scope is not None and compile_mode not in COMPILE_MODES:
        raise ValueError(f"compile_mode must be one of {', '.join(COMPILE_MODES)}.")
    lora_scope = config.get("lora_scope", "attention")
    if lora_scope == "denoiser":
        config["lora_depthwise"] = True
    full_attention = config.get("full_attention", False)
    previous_config = initial_checkpoint["config"] if initial_checkpoint is not None else {}
    previous_scope = previous_config.get("lora_scope", "attention")
    merge_attention_lora = full_attention and "attention_lora" in previous_config
    if merge_attention_lora and previous_scope != "attention":
        raise ValueError("Use an attention-only LoRA checkpoint to initialize full attention training.")
    expand_lora = (
        lora_scope == "denoiser" and "attention_lora" in previous_config
        and previous_scope == "attention"
    )
    expand_depthwise = (
        lora_scope == "denoiser" and previous_scope == "denoiser" and "attention_lora" in previous_config
        and not previous_config.get("lora_depthwise", False)
    )
    if merge_attention_lora:
        model_config = dict(config, full_attention=False, attention_lora=previous_config["attention_lora"])
    elif expand_lora or expand_depthwise:
        model_config = dict(config, lora_scope=previous_scope, lora_depthwise=False)
    else:
        model_config = config
    workers = 1 if config.get("num_workers", 1) > 0 else 0
    if latent_cache is None:
        data = TryOnDataset(
            manifest, *sizes["noisy"], limit=limit, person_size=sizes["person"], garment_size=sizes["garment"],
            require_edit_mask=attention_loss_weight is not None,
        )
        model, vae = load_models(model_config, device)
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
        model = load_denoiser(model_config, device)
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
    if not full_attention and "attention_lora" not in config:
        set_trainable_blocks(model, config["train_last_blocks"])
    if initial_checkpoint is not None:
        restore_training_weights(model, initial_checkpoint["weights"])
        print(f"Loaded weights at step {start_step}. Training through step {end_step} with a new optimizer.", flush=True)
    if merge_attention_lora:
        set_trainable_attention(model)
        print("Folded the existing LoRA deltas into the attention weights.", flush=True)
    elif expand_lora:
        add_denoiser_projection_lora(model, **config["attention_lora"])
    elif expand_depthwise:
        add_depthwise_lora(model, **config["attention_lora"])
    if compile_scope == "model":
        model.compile(mode=compile_mode, dynamic=False)
    elif compile_scope == "mix-ffn":
        # Compile each shared-shape Mix-FFN. Keep attention eager for stable FP16 gradients.
        for block in model.blocks:
            block.ff.compile(mode=compile_mode, dynamic=False)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=cuda)
    print(f"Trainable parameters: {sum(parameter.numel() for parameter in trainable):,}", flush=True)
    print(f"Learning rate: {learning_rate:g}.", flush=True)
    if full_attention:
        print("Training full self-attention weights.", flush=True)
    elif "attention_lora" in config:
        print(f"LoRA scope: {lora_scope}.", flush=True)
    if attention_loss_weight is not None:
        print(f"Attention localization loss weight: {attention_loss_weight:g}.", flush=True)
    print(
        f"Backbone dtype: {model.patch_embed.proj.weight.dtype}. "
        f"Trainable dtype: {trainable[0].dtype}. AMP: {'fp16' if cuda else 'off'}. "
        f"Compile scope: {compile_scope or 'off'}. Compile mode: {compile_mode if compile_scope else 'off'}. "
        f"Non-blocking uploads: {cuda}. "
        f"Gradient checkpointing: {model.gradient_checkpointing}.",
        flush=True,
    )

    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    updates = 0
    output = Path(output)
    step_times = []
    benchmark_cuda = cuda and timing_warmup_steps is not None
    show_bar = progress == "bar" or (progress == "auto" and sys.stderr.isatty())
    columns, rows = get_terminal_size(fallback=(100, 24))
    # Keep both losses ahead of the progress bar and timing fields on narrow terminals.
    attention_bar_format = "{n_fmt}/{total_fmt}{postfix} |{bar}| [{elapsed}<{remaining}, {rate_fmt}]"
    # AOTAutograd must trace the same autocast context as the actual backward pass.
    backward_autocast = (
        functorch_config.patch(backward_pass_autocast="off") if compile_scope == "model" else nullcontext()
    )
    with backward_autocast, tqdm(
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
                loss_value = flow_value = loss.item()
                attention_value = None
            else:
                loss_value, flow_value, attention_value = torch.stack(
                    (loss.detach(), flow_mse.detach(), attention_loss.detach())
                ).tolist()
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"Non-finite loss at step {step}.")
            loss_history.append({
                "step": step,
                "loss": loss_value,
                "flow_loss": flow_value,
                "attention_loss": attention_value,
                "attention_loss_weight": attention_loss_weight,
            })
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
                if attention_value is not None:
                    metrics["attention_loss"] = f"{attention_value:.5f}"
                if show_bar:
                    bar.set_postfix(metrics, refresh=False)
                else:
                    values = " ".join(f"{key}={value}" for key, value in metrics.items())
                    print(f"step {step}/{end_step} {values}", flush=True)
            if benchmark_cuda:
                torch.cuda.synchronize(device)
            step_times.append(perf_counter() - step_started)
            validated = validation is not None and updates and step % validate_every == 0
            if validated:
                optimizer.zero_grad(set_to_none=True)
                bar.write(f"Running validation at step {step}...")
                values = validation.run(model, output, step)
                validation_history.append(values)
                metrics = " ".join(f"{key}={value:.5f}" for key, value in values.items() if key != "step")
                bar.write(f"validation step {step} {metrics}")
            if updates and (validated or step % config["save_every"] == 0 or step == end_step):
                save_training_weights(
                    output / "latest.pt", model, config, step, loss_history=loss_history,
                    validation_history=validation_history or None,
                )
                save_loss_history(
                    output, loss_history, show_attention_loss=attention_loss_weight is not None,
                    validation_history=validation_history,
                )
                if validation_history:
                    save_validation_history(output, validation_history)
                bar.write(f"Saved checkpoint, loss history and plots at step {step} to {output}.")
            bar.update()
            step_started = perf_counter()
    if not updates:
        raise FloatingPointError("AMP skipped all parameter updates.")
    print(f"Optimizer updates: {updates}/{max_steps}.", flush=True)
    print(f"First step: {step_times[0]:.3f} s.", flush=True)
    if timing_warmup_steps is not None:
        measured = step_times[timing_warmup_steps:]
        median, p95 = np.percentile(measured, (50, 95))
        print(
            f"After {timing_warmup_steps} warm-up steps ({len(measured)} measured): "
            f"mean {np.mean(measured):.3f}, median {median:.3f}, p95 {p95:.3f} s/step.",
            flush=True,
        )
    elif max_steps > 1:
        print(f"Mean after first step: {np.mean(step_times[1:]):.3f} s/step.", flush=True)
    if cuda:
        memory_mib = torch.cuda.max_memory_allocated(device) / 2**20
        print(f"Peak CUDA allocation: {memory_mib:.0f} MiB.", flush=True)
        if benchmark_cuda:
            reserved_mib = torch.cuda.max_memory_reserved(device) / 2**20
            print(f"Peak CUDA reserved: {reserved_mib:.0f} MiB.", flush=True)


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
    parser.add_argument(
        "--learning-rate", "--lr", type=float, help="Override AdamW learning rate from the config or checkpoint",
    )
    finetune = parser.add_mutually_exclusive_group()
    finetune.add_argument(
        "--lora-scope", choices=LORA_SCOPES, help="Apply LoRA to attention or to all denoiser linear and convolutional layers",
    )
    finetune.add_argument("--full-attention", action="store_true", help="Fine-tune the full self-attention weights directly")
    for stream in IMAGE_STREAMS:
        parser.add_argument(f"--{stream}-size", type=parse_image_size, metavar="WIDTHxHEIGHT",
                            help=f"Override the {stream} image size in the config or checkpoint")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument(
        "--compile-scope", choices=("mix-ffn", "model"),
        help="Enable torch.compile for the Mix-FFN modules or the whole denoiser on CUDA",
    )
    parser.add_argument("--compile-mode", choices=COMPILE_MODES, help="Enable torch.compile with this Inductor mode")
    parser.add_argument("--no-compile", action="store_true", help="Train without torch.compile")
    parser.add_argument(
        "--timing-warmup-steps", type=int, help="Skip this many initial steps when reporting benchmark timings",
    )
    parser.add_argument(
        "--gradient-checkpointing", action=argparse.BooleanOptionalAction,
        help="Override gradient checkpointing from the config or checkpoint",
    )
    parser.add_argument(
        "--attention-loss", action=argparse.BooleanOptionalAction,
        help="Train with garment attention localization using masks from the image manifest or latent cache",
    )
    parser.add_argument("--attention-loss-weight", type=float, help="Localization loss multiplier (default: 1.0)")
    parser.add_argument("--validate", action=argparse.BooleanOptionalAction, help="Run periodic held-out validation")
    parser.add_argument("--validation-cache", type=Path, help="Held-out HDF5 latent cache with edit masks")
    parser.add_argument("--validate-every", type=int, default=200, help="Training steps between validation runs")
    parser.add_argument("--validation-inference-steps", type=int, default=20, help="Denoising steps for each preview")
    parser.add_argument("--progress", choices=("auto", "bar", "log"), default="auto",
                        help="Use a terminal progress bar or periodic text logs (default: auto)")
    parser.add_argument("--native-checkpoint", type=Path, help="Optional local NVlabs SANA 0.6B .pth")
    args = parser.parse_args()
    if args.manifest is None and args.latent_cache is None:
        parser.error("Provide --manifest or --latent-cache.")
    if args.validate and args.validation_cache is None:
        parser.error("--validate requires --validation-cache.")
    if args.validate and (args.validate_every < 1 or args.validation_inference_steps < 1):
        parser.error("--validate-every and --validation-inference-steps must be positive.")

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
    if args.compile_scope is not None:
        config["compile_scope"] = args.compile_scope
    if args.compile_mode is not None:
        config["compile_mode"] = args.compile_mode
    if args.compile_scope is not None or args.compile_mode is not None:
        config["compile"] = True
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
    if args.learning_rate is not None:
        config["learning_rate"] = args.learning_rate
    if args.lora_scope is not None:
        if config.get("full_attention", False):
            parser.error("Start from a model config or a LoRA checkpoint to select a LoRA scope.")
        config["lora_scope"] = args.lora_scope
    if args.full_attention:
        config["full_attention"] = True
        config.pop("attention_lora", None)
        config.pop("lora_scope", None)
        config.pop("lora_depthwise", None)
    if args.native_checkpoint:
        config["native_checkpoint"] = str(args.native_checkpoint.resolve())
    steps = config["max_steps"] if args.max_steps is None else args.max_steps
    train(
        config, args.manifest, args.output, resolve_device(args.device), steps, args.limit, args.progress,
        initial_checkpoint, latent_cache=args.latent_cache, timing_warmup_steps=args.timing_warmup_steps,
        validation_cache=args.validation_cache if args.validate else None, validate_every=args.validate_every,
        validation_inference_steps=args.validation_inference_steps,
    )


if __name__ == "__main__":
    main()
