"""Create a training cache containing DC-AE latents and SCHP-LIP edit masks."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch
from torch.nn import functional as F
from tqdm.auto import tqdm

from .dataset import FIELDS, TryOnDataset, load_image, load_rgb_image
from .human_parsing import EDIT_LABELS, PARSER_FILE, PARSER_REPO, PARSER_REVISION, load_parser, parse_clothing_mask
from .latent_cache import CACHE_VERSION, image_sizes_json, manifest_sha256
from .runtime import encode, get_image_sizes, load_vae, read_config, resolve_device


def encode_images(cache, data, config, device, batch_size):
    vae = load_vae(config, device)
    stride = vae.spatial_compression_ratio
    channels = vae.config.latent_channels
    cache.attrs["spatial_compression_ratio"] = stride
    cache.attrs["latent_channels"] = channels
    cache.attrs["scaling_factor"] = float(vae.config.scaling_factor)
    count = len(data)
    with ThreadPoolExecutor(max_workers=min(4, batch_size)) as pool:
        for role in FIELDS:
            height, width = data.image_sizes[role]
            if height % stride or width % stride:
                raise ValueError(f"Image size {(height, width)} is not divisible by DC-AE stride {stride}.")
            field = cache.create_dataset(role, shape=(count, channels, height // stride, width // stride), dtype="f4")
            load_pixels = partial(load_image, height=height, width=width)
            with tqdm(total=count, desc=f"DC-AE {role}", unit="image") as progress:
                for start in range(0, count, batch_size):
                    stop = min(start + batch_size, count)
                    paths = [item[role] for item in data.items[start:stop]]
                    pixels = torch.stack(list(pool.map(load_pixels, paths)))
                    latents = encode(vae, pixels, device).cpu().numpy()
                    if not np.isfinite(latents).all():
                        raise FloatingPointError(f"Non-finite {role} latents in rows {start}:{stop}.")
                    field[start:stop] = latents
                    progress.update(stop - start)


def write_edit_masks(cache, data, parser_device):
    cache.attrs["mask_parser"] = f"{PARSER_REPO}/{PARSER_FILE}"
    cache.attrs["mask_parser_revision"] = PARSER_REVISION
    cache.attrs["mask_parser_device"] = parser_device
    cache.attrs["mask_class_ids"] = EDIT_LABELS
    count = len(data)
    grid = cache["target"].shape[-2:]
    masks = cache.create_dataset("edit_mask", shape=(count, 1, *grid), dtype="f4")
    coverage = cache.create_dataset("mask_coverage", shape=(count, 3), dtype="f4")
    coverage.attrs["columns"] = ("person", "target", "union")
    target_size = data.image_sizes["target"]
    session = load_parser(device=parser_device)
    empty = 0
    for index, item in enumerate(tqdm(data.items, desc="SCHP edit masks", unit="pair")):
        person, target = (
            parse_clothing_mask(session, load_rgb_image(item[role], *target_size), device=parser_device)
            for role in ("person", "target")
        )
        union = np.logical_or(person, target)
        mask = torch.from_numpy(union.astype(np.float32)).unsqueeze(0)
        masks[index] = F.adaptive_avg_pool2d(mask, grid).numpy()
        coverage[index] = (person.mean(), target.mean(), union.mean())
        empty += not union.any()
    cache.attrs["empty_edit_masks"] = empty
    print(f"Mask stats: {empty}/{count} empty edit masks; mean union coverage {coverage[:, 2].mean():.1%}.", flush=True)


def build_cache(manifest, output, config, device, batch_size, parser_device, limit=None):
    if batch_size < 1 or (limit is not None and limit < 1):
        raise ValueError("batch size and limit must be positive.")
    manifest, output = Path(manifest).expanduser().resolve(), Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    sizes = get_image_sizes(config)
    data = TryOnDataset(manifest, *sizes["noisy"], person_size=sizes["person"], garment_size=sizes["garment"], limit=limit)
    for item in data.items:
        for path in item.values():
            if not path.is_file():
                raise FileNotFoundError(path)
    checksum = manifest_sha256(manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".latent-cache-", dir=output.parent) as temporary:
        pending = Path(temporary) / output.name
        with h5py.File(pending, "w") as cache:
            cache.attrs["format_version"] = CACHE_VERSION
            cache.attrs["num_examples"] = len(data)
            cache.attrs["image_sizes"] = image_sizes_json(config)
            cache.attrs["vae_model"] = str(config["vae_model"])
            cache.attrs["manifest_sha256"] = checksum
            paths = [[os.path.relpath(item[role], manifest.parent) for role in FIELDS] for item in data.items]
            cache.create_dataset("paths", data=paths, dtype=h5py.string_dtype(encoding="utf-8"))
            cache["paths"].attrs["columns"] = FIELDS

            encode_images(cache, data, config, device, batch_size)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            write_edit_masks(cache, data, parser_device)
        if manifest_sha256(manifest) != checksum:
            raise ValueError("The manifest changed while the cache was being built.")
        os.link(pending, output)
    print(f"Cached {len(data):,} triplets in {output} ({output.stat().st_size / 1e6:.1f} MB).", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), help="DC-AE device (default: auto)")
    parser.add_argument("--batch-size", type=int, default=4, help="DC-AE encoding batch size (default: 4)")
    parser.add_argument("--parser-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--limit", type=int, help="Cache only the first N triplets")
    args = parser.parse_args()
    build_cache(args.manifest, args.output, read_config(args.config), resolve_device(args.device), args.batch_size,
                args.parser_device, args.limit)


if __name__ == "__main__":
    main()
