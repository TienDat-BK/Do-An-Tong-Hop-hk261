"""Plot garment attention from the noisy grid during SANA VTON inference."""

import argparse
from pathlib import Path

import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from sana_vton.dataset import load_rgb_image
from sana_vton.inference import generate_tryon, load_inference_model
from sana_vton.runtime import get_image_sizes, resolve_device


def save_attention_plot(path, references, snapshots, blocks, steps, seed, *, scale_by, fixed_vmax):
    figure = Figure(figsize=(2.2 * max(3, len(snapshots)) + 1.2, 3 + 2.25 * len(blocks)), layout="constrained")
    FigureCanvasAgg(figure)
    scale = f"per-{scale_by} min–max" if fixed_vmax is None else "shared scale"
    figure.suptitle(f"Noisy → garment attention · {scale} · seed {seed}")
    inputs, attention = figure.subfigures(2, 1, height_ratios=[2.5, 2.15 * len(blocks)])
    for axis, (title, image) in zip(inputs.subplots(1, 3), references, strict=True):
        axis.imshow(image)
        axis.set_title(title)
        axis.axis("off")

    axes = attention.subplots(len(blocks), len(snapshots), squeeze=False)
    for row, index in enumerate(blocks):
        bounds = None
        if fixed_vmax is not None:
            bounds = (0, fixed_vmax)
        elif scale_by == "block":
            bounds = (
                min(maps[row].min().item() for _, maps in snapshots.values()),
                max(maps[row].max().item() for _, maps in snapshots.values()),
            )
        for column, (step, (timestep, maps)) in enumerate(snapshots.items()):
            axis = axes[row, column]
            grid = maps[row]
            vmin, vmax = (grid.min().item(), grid.max().item()) if bounds is None else bounds
            constant = vmin == vmax
            # Color a constant grid at the midpoint and show its single raw value.
            low, high = (vmin - 0.5, vmax + 0.5) if constant else (vmin, vmax)
            heatmap = axis.imshow(grid, cmap="magma", vmin=low, vmax=high, interpolation="nearest")
            axis.set(xticks=[], yticks=[])
            if row == 0:
                axis.set_title(f"Step {step}/{steps} · t={timestep:g}")
            if column == 0:
                axis.set_ylabel(f"Block {index}")
            if bounds is None:
                label = f"{vmin:.2%} (constant)" if constant else f"{vmin:.2%}–{vmax:.2%}"
                axis.set_xlabel(label)
        if fixed_vmax is None and scale_by == "block":
            if constant:
                axes[row, -1].annotate(f"{vmin:.2%}\nconstant", (1.08, 0.5), xycoords="axes fraction", va="center")
            else:
                attention.colorbar(
                    heatmap, ax=axes[row].tolist(), format=PercentFormatter(xmax=1),
                    ticks=[vmin, (vmin + vmax) / 2, vmax],
                )
    if fixed_vmax is not None:
        clipped = any(maps.max() > fixed_vmax for _, maps in snapshots.values())
        attention.colorbar(
            heatmap, ax=axes.ravel().tolist(), format=PercentFormatter(xmax=1),
            label="Attention mass on garment keys", extend="max" if clipped else "neither",
        )
    figure.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--person", type=Path, required=True)
    parser.add_argument("--garment", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--native-checkpoint", type=Path, help="Override the original NVlabs .pth path")
    parser.add_argument("--blocks", type=int, nargs="+", default=[4, 13, 22, 27],
                        help="Zero-based block indices (default: 4 13 22 27)")
    parser.add_argument("--capture-steps", type=int, nargs="+",
                        help="One-based sampling steps (default: first, one third, two thirds, and last)")
    parser.add_argument("--scale", choices=("panel", "block"), default="panel",
                        help="Min–max per heatmap (default), or shared across steps in each block")
    parser.add_argument("--vmax", type=float, help="Override --scale with a fixed range from 0 to this value")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive.")
    if args.vmax is not None and not 0 < args.vmax <= 1:
        parser.error("--vmax must be greater than 0 and at most 1.")
    capture_steps = set(args.capture_steps or (1 + round(i * (args.steps - 1) / 3) for i in range(4)))
    if min(capture_steps) < 1 or max(capture_steps) > args.steps:
        parser.error("--capture-steps must be between 1 and --steps.")

    device = resolve_device(args.device)
    model, vae, config = load_inference_model(args.checkpoint, device, args.native_checkpoint)
    blocks = sorted(set(args.blocks))
    if min(blocks) < 0 or max(blocks) >= len(model.blocks):
        parser.error(f"--blocks must be between 0 and {len(model.blocks) - 1}.")

    snapshots = {}
    step = 0

    def predict(noisy, timestep, person, garment):
        nonlocal step
        step += 1
        if step not in capture_steps:
            return model(noisy, timestep, person, garment)
        maps = dict.fromkeys(blocks)
        velocity = model(noisy, timestep, person, garment, garment_attention_maps=maps)
        grids = torch.stack([maps[index][0].mean(dim=0) for index in blocks]).reshape(len(blocks), *noisy.shape[-2:])
        snapshots[step] = (timestep[0].item(), grids.cpu().numpy())
        return velocity

    image = generate_tryon(predict, vae, config, args.person, args.garment, steps=args.steps, seed=args.seed, device=device)
    sizes = get_image_sizes(config)
    references = (
        ("Person", load_rgb_image(args.person, *sizes["person"])),
        ("Garment", load_rgb_image(args.garment, *sizes["garment"])),
        ("Generated try-on", image),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tryon_path = args.output_dir / "tryon.png"
    plot_path = args.output_dir / "attention_maps.png"
    image.save(tryon_path)
    save_attention_plot(plot_path, references, snapshots, blocks, args.steps, args.seed,
                        scale_by=args.scale, fixed_vmax=args.vmax)
    print(f"Captured steps: {', '.join(f'{step} (t={t:g})' for step, (t, _) in snapshots.items())}")
    print(tryon_path)
    print(plot_path)


if __name__ == "__main__":
    main()
