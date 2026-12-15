"""Inspect a CURVTON edit mask and its downsampling to the DC-AE grid."""

import argparse
import csv
import re
from pathlib import Path

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image, ImageOps
from torch.nn import functional as F

from sana_vton.human_parsing import EDIT_LABELS, load_parser, parse_clothing_mask

DC_AE_STRIDE = 32
OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "sana_vton/outputs/human_parsing_masks"


def resolve_pair(garment, manifest=None):
    garment = garment.expanduser().absolute()
    resolved_garment = garment.resolve()
    candidates = [manifest.expanduser().resolve()] if manifest is not None else [
        parent / "train.csv" for parent in garment.parents if (parent / "train.csv").is_file()
    ]
    for candidate in candidates:
        with candidate.open(newline="", encoding="utf-8-sig") as stream:
            rows = csv.DictReader(stream)
            if not {"person", "garment", "target"}.issubset(rows.fieldnames or ()):
                continue
            matches = {
                ((candidate.parent / row["person"].strip()).resolve(),
                 (candidate.parent / row["target"].strip()).resolve())
                for row in rows if (candidate.parent / row["garment"].strip()).resolve() == resolved_garment
            }
        if len(matches) > 1:
            raise ValueError(f"{garment} has more than one person/target pair in {candidate}.")
        if matches:
            person, target = matches.pop()
            return person, target, candidate.parent.name
    if manifest is not None:
        raise ValueError(f"No matching garment in {manifest}: {garment}")

    # Raw CURVTON directories can also be paired by the filename without a manifest.
    for folder in garment.parents:
        if folder.name not in ("garment", "cloth_image"):
            continue
        person_stem = re.match(r"^[mf]h_\d+_e\d+(?=_|$)", garment.stem, flags=re.IGNORECASE)
        if person_stem:
            person_folder, target_folder = (("person", "target") if folder.name == "garment"
                                             else ("initial_person_image", "tryon_image"))
            parent = garment.relative_to(folder).parent
            people = list((folder.parent / person_folder / parent).glob(f"{person_stem.group()}.*"))
            targets = list((folder.parent / target_folder / parent).glob(f"{garment.stem}.*"))
            if len(people) == len(targets) == 1:
                return people[0], targets[0], folder.parent.name
        break
    raise ValueError(f"Could not pair {garment}. Pass --manifest with person, garment and target columns.")


def read_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def mask_comparison(person, target, garment, person_mask, target_mask, output_dir):
    width, height = target.size
    mask = np.logical_or(person_mask, target_mask)
    grid_h, grid_w = max(1, height // DC_AE_STRIDE), max(1, width // DC_AE_STRIDE)
    grid = F.adaptive_avg_pool2d(torch.from_numpy(mask.astype(np.float32))[None, None], (grid_h, grid_w))
    restored = F.interpolate(grid, size=(height, width), mode="nearest")[0, 0].numpy()
    grid = grid[0, 0].numpy()

    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, pixels in (("edit_mask.png", mask), ("mask_x32.png", grid),
                             ("mask_x32_upsampled.png", restored)):
        Image.fromarray(np.rint(pixels * 255).astype(np.uint8)).save(output_dir / filename)

    color = np.array([0, 220, 145], dtype=np.float32)
    alpha = 0.5 * restored[..., None]
    overlay = (np.asarray(target) * (1 - alpha) + color * alpha).astype(np.uint8)
    panels = (
        ("Person input", person), ("Try-on target", target), ("Garment reference", garment),
        ("Person clothing mask", person_mask), ("Target clothing mask", target_mask),
        (f"Pixel edit mask ({width}×{height})", mask),
        (f"DC-AE /32 grid ({grid_w}×{grid_h})", grid),
        (f"Grid upsampled ({width}×{height})", restored), ("Upsampled grid on target", overlay),
    )
    figure = Figure(figsize=(10, 10), layout="constrained")
    FigureCanvasAgg(figure)
    for axes, (title, image) in zip(figure.subplots(3, 3).flat, panels, strict=True):
        axes.set_title(title, fontsize=11)
        if isinstance(image, np.ndarray) and image.ndim == 2:
            axes.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        else:
            axes.imshow(image)
        axes.axis("off")
    comparison = output_dir / "comparison.png"
    figure.savefig(comparison, dpi=150)
    print(f"Mask: {width}x{height} -> {grid_w}x{grid_h} -> {width}x{height}")
    print(f"Edit mask coverage: person={person_mask.mean():.1%}, target={target_mask.mean():.1%}, union={mask.mean():.1%}")
    print(f"Comparison: {comparison}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("garment", type=Path, help="Path to a garment image in a CURVTON triplet")
    parser.add_argument("--manifest", type=Path, help="CSV to use instead of searching for train.csv")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--parsing-model", type=Path, help="Local IDM-VTON parsing_lip.onnx checkpoint")
    parser.add_argument("--classes", type=int, metavar="ID", nargs="+", default=EDIT_LABELS,
                        help="LIP class IDs to include (default: 5 6 7 = upper-clothes, dress, coat)")
    args = parser.parse_args()
    if any(label < 0 or label >= 20 for label in args.classes):
        parser.error("LIP class IDs must be between 0 and 19.")

    person_path, target_path, dataset = resolve_pair(args.garment, args.manifest)
    person, target, garment = map(read_rgb, (person_path, target_path, args.garment.expanduser()))
    if person.width * target.height != person.height * target.width:
        raise ValueError("Person and target need the same aspect ratio and framing to align their masks.")
    output_dir = args.output_dir or OUTPUT_ROOT / dataset / args.garment.stem
    print(f"Person: {person_path}\nTarget: {target_path}\nLIP classes: {', '.join(map(str, args.classes))}")
    session = load_parser(args.parsing_model)
    person_mask = parse_clothing_mask(session, person, args.classes)
    target_mask = parse_clothing_mask(session, target, args.classes)
    if person.size != target.size:
        person_mask = np.asarray(Image.fromarray(person_mask).resize(target.size, Image.Resampling.NEAREST))
    mask_comparison(person, target, garment, person_mask, target_mask, output_dir)


if __name__ == "__main__":
    main()
