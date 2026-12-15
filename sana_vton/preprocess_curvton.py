"""Center-crop CURVTON people and targets, and resize reference garments."""

import argparse
import csv
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageOps
from tqdm.auto import tqdm

from .dataset import FIELDS
from .runtime import get_image_sizes, read_config

DEFAULT_CONFIG = Path(__file__).with_name("configs") / "sana_600m_512x1024_vton.yaml"


def image_jobs(manifest, output, content, sizes, limit):
    destinations = {}
    rows = []
    with io.StringIO(content.decode("utf-8-sig"), newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError(f"{manifest} must contain {', '.join(FIELDS)} columns.")
        for row in islice(reader, limit):
            result = {}
            for role in FIELDS:
                filename = (row[role] or "").strip()
                if not filename:
                    raise ValueError(f"{manifest}:{reader.line_num} is missing the {role} path.")
                source = (manifest.parent / filename).resolve()
                relative = Path(role) / source.name
                height, width = sizes["noisy" if role == "target" else role]
                job = (source, output / relative, role, (width, height))
                existing = destinations.setdefault(relative, job)
                if existing != job:
                    raise ValueError(f"Multiple source images would write to {relative}.")
                result[role] = relative.as_posix()
            rows.append(result)
    if not rows:
        raise ValueError(f"No examples in {manifest}.")
    return rows, destinations.values()


def prepare_image(job, jpeg_quality):
    source, destination, role, size = job
    if destination.is_file():
        with Image.open(destination) as image:
            if image.size != size:
                raise ValueError(f"{destination} has size {image.size}, expected {size}.")
        return

    with Image.open(source) as original:
        image_format = original.format
        image = ImageOps.exif_transpose(original).convert("RGB")
    if role == "garment":
        result = image.resize(size, Image.Resampling.LANCZOS)
    else:
        result = ImageOps.fit(image, size, Image.Resampling.LANCZOS, centering=(0.5, 0.5))

    options = {"quality": jpeg_quality} if image_format == "JPEG" else {}
    with NamedTemporaryFile(dir=destination.parent, prefix=".image-", delete=False) as stream:
        pending = Path(stream.name)
        try:
            result.save(stream, format=image_format, **options)
            stream.close()
            pending.replace(destination)
        finally:
            pending.unlink(missing_ok=True)


def preprocess(manifest, config, output, workers, jpeg_quality, limit=None):
    if workers < 1 or (limit is not None and limit < 1) or not 1 <= jpeg_quality <= 100:
        raise ValueError("Workers and limit must be positive. JPEG quality must be between 1 and 100.")
    manifest, output = Path(manifest).resolve(), Path(output).resolve()
    sizes = get_image_sizes(read_config(config))
    content = manifest.read_bytes()
    rows, jobs = image_jobs(manifest, output, content, sizes, limit)
    for source, _, _, _ in jobs:
        if not source.is_file():
            raise FileNotFoundError(source)

    settings = {
        "manifest": str(manifest),
        "manifest_sha256": hashlib.sha256(content).hexdigest(),
        "sizes": {role: list(size) for role, size in sizes.items()},
        "jpeg_quality": jpeg_quality,
        "limit": limit,
    }
    profile = output / ".preprocess.json"
    if output.exists():
        if not profile.is_file() or json.loads(profile.read_text("utf-8")) != settings:
            raise ValueError(f"Choose a new output directory or reuse the original settings for {output}.")
    else:
        output.mkdir(parents=True)
        profile.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    for role in FIELDS:
        (output / role).mkdir(exist_ok=True)

    process = partial(prepare_image, jpeg_quality=jpeg_quality)
    remaining = iter(jobs)
    with ThreadPoolExecutor(max_workers=workers) as pool, tqdm(total=len(jobs), unit="image") as progress:
        while chunk := list(islice(remaining, workers * 8)):
            for _ in pool.map(process, chunk):
                progress.update()

    with NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=output, delete=False) as stream:
        pending = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            stream.close()
            pending.replace(output / "train.csv")
        finally:
            pending.unlink(missing_ok=True)
    print(f"Prepared {len(jobs):,} images for {len(rows):,} triplets: {output / 'train.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="CSV with person, garment and target columns")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--limit", type=int, help="Process only the first N triplets")
    args = parser.parse_args()
    preprocess(args.manifest, args.config, args.output, args.workers, args.jpeg_quality, args.limit)


if __name__ == "__main__":
    main()
