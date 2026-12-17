"""Compose report figures from CURVTON data and executed project diagnostics."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image, ImageOps


def read_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def panel(axis, pixels, title, *, mask=False):
    axis.imshow(pixels, **({"cmap": "gray", "vmin": 0, "vmax": 1,
                           "interpolation": "nearest"} if mask else {}))
    axis.set_title(title, fontsize=12, pad=8)
    axis.axis("off")


def save(figure, output, filename):
    FigureCanvasAgg(figure)
    figure.savefig(output / filename, dpi=220, facecolor="white", bbox_inches="tight")
    print(f"Saved {output / filename}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("report/figure_assets"))
    parser.add_argument("--output", type=Path, default=Path("report/Images"))
    args = parser.parse_args()
    assets, output = args.assets, args.output
    output.mkdir(parents=True, exist_ok=True)
    raw = {role: read_rgb(assets / "raw" / f"{role}.png")
           for role in ("person", "garment", "target")}
    prepared = {role: read_rgb(assets / "prepared" / role / f"{role}.png")
                for role in raw}

    figure = Figure(figsize=(10, 3.6), layout="constrained")
    for axis, role, title in zip(figure.subplots(1, 3), raw,
                                 ("Source person", "Reference garment", "Target (dataset)"), strict=True):
        panel(axis, raw[role], title)
    save(figure, output, "triplet_example.png")

    figure = Figure(figsize=(10, 4.2), layout="constrained")
    axes = figure.subplots(1, 4, gridspec_kw={"width_ratios": (1.35, 0.7, 0.7, 1.2)})
    original = raw["person"]
    width, height = original.size
    crop_width = height * prepared["person"].width / prepared["person"].height
    left = (width - crop_width) / 2
    panel(axes[0], original, "Original + center crop")
    axes[0].add_patch(Rectangle((left, 0), crop_width, height,
                               fill=False, edgecolor="#D55E00", linewidth=2))
    panel(axes[1], prepared["person"], "Person\n512 x 1024")
    panel(axes[2], prepared["target"], "Target\n512 x 1024")
    panel(axes[3], prepared["garment"], "Garment\n512 x 512")
    save(figure, output, "preprocess_example.png")

    parsing = assets / "parsing"
    if not (parsing / "soft_mask.npy").is_file():
        import torch
        from torch.nn import functional as F
        from sana_vton.human_parsing import load_parser, parse_clothing_mask

        session = load_parser()
        masks = {role: parse_clothing_mask(session, prepared[role])
                 for role in ("person", "target")}
        for role, mask in masks.items():
            Image.fromarray(mask.astype("uint8") * 255).save(parsing / f"{role}_mask.png")
        union_mask = np.logical_or(masks["person"], masks["target"])
        grid = (prepared["target"].height // 32, prepared["target"].width // 32)
        soft = F.adaptive_avg_pool2d(
            torch.from_numpy(union_mask.astype("float32"))[None, None], grid
        )[0, 0].numpy()
        np.save(parsing / "soft_mask.npy", soft)
        original_union = np.asarray(Image.open(parsing / "edit_mask.png")) > 0
        if not np.array_equal(original_union, union_mask):
            raise ValueError("Parsing output differs from the project diagnostic run.")
    person_mask = np.asarray(Image.open(parsing / "person_mask.png"), dtype=float) / 255
    target_mask = np.asarray(Image.open(parsing / "target_mask.png"), dtype=float) / 255
    union = np.asarray(Image.open(parsing / "edit_mask.png"), dtype=float) / 255
    # The PNG preview is quantized; use the float array saved from the parser run.
    soft = np.load(parsing / "soft_mask.npy")
    overlay = np.array(prepared["target"], dtype=float)
    alpha = 0.45 * union[..., None]
    overlay = np.rint(overlay * (1 - alpha) + np.array([0, 190, 140]) * alpha).astype("uint8")
    figure = Figure(figsize=(11, 4.1), layout="constrained")
    entries = (
        (prepared["person"], "Person", False),
        (prepared["target"], "Target", False),
        (person_mask, "Person mask", True),
        (target_mask, "Target mask", True),
        (overlay, "Union overlay", False),
        (soft, f"Soft mask\n{soft.shape[1]} x {soft.shape[0]}", True),
    )
    for axis, (pixels, title, is_mask) in zip(figure.subplots(1, 6), entries, strict=True):
        panel(axis, pixels, title, mask=is_mask)
    save(figure, output, "parsing_example.png")

    source = read_rgb(assets / "reconstruction" / "input.png")
    reconstruction = read_rgb(assets / "reconstruction" / "reconstruction.png")
    if source.size != prepared["target"].size or not np.array_equal(source, prepared["target"]):
        raise ValueError("DC-AE input must match the preprocessed target image.")
    width, height = source.size
    roi = (round(0.25 * width), round(0.16 * height),
           round(0.75 * width), round(0.41 * height))
    figure = Figure(figsize=(9.2, 5.8), layout="constrained")
    grid = figure.add_gridspec(2, 3, width_ratios=(1, 1, 1.05))
    for column, image, title in ((0, source, "Input: 512 x 1024"),
                                  (1, reconstruction, "DC-AE reconstruction")):
        axis = figure.add_subplot(grid[:, column])
        panel(axis, image, title)
        axis.add_patch(Rectangle(roi[:2], roi[2] - roi[0], roi[3] - roi[1],
                                 fill=False, edgecolor="#D55E00", linewidth=1.5))
    panel(figure.add_subplot(grid[0, 2]), source.crop(roi), "Input detail")
    panel(figure.add_subplot(grid[1, 2]), reconstruction.crop(roi), "Reconstruction detail")
    save(figure, output, "dcae_reconstruction.png")

    provenance = json.loads((assets / "source.json").read_text(encoding="utf-8-sig"))
    provenance["software"] = {name: version(name) for name in
                              ("torch", "diffusers", "onnxruntime", "numpy", "Pillow")}
    provenance["raw_sha256"] = {
        role: hashlib.sha256((assets / "raw" / f"{role}.png").read_bytes()).hexdigest()
        for role in raw
    }
    provenance["prepared_sizes_width_height"] = {role: image.size for role, image in prepared.items()}
    provenance["mask_coverage"] = {
        "person": float(person_mask.mean()), "target": float(target_mask.mean()),
        "union": float(union.mean()), "soft": float(soft.mean()),
    }
    provenance["soft_mask_shape"] = list(soft.shape)
    provenance["parser"] = {
        "model": "yisol/IDM-VTON/humanparsing/parsing_lip.onnx",
        "revision": "585a32e74aee241cbc0d0cc3ab21392ca58c916a",
        "class_ids": [5, 6, 7], "device": "cpu",
    }
    provenance["reconstruction_roi_xyxy"] = roi
    provenance["dc_ae"] = {
        "model": "mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers",
        "input": "prepared/target/target.png", "device": "cpu",
    }
    cache = Path(".venv/hf-cache/hub/models--mit-han-lab--dc-ae-f32c32-sana-1.1-diffusers")
    if (cache / "refs/main").is_file():
        provenance["dc_ae"]["revision"] = (cache / "refs/main").read_text().strip()
    (assets / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
