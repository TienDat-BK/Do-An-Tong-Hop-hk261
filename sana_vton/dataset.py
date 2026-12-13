"""Read a manifest of aligned person, garment and target images."""

import csv
from itertools import chain, islice, repeat
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, Sampler, default_collate

FIELDS = ("person", "garment", "target")


def load_image(path, height, width):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image = ImageOps.pad(image, (width, height), method=Image.Resampling.LANCZOS, color="white")
        pixels = np.array(image, dtype=np.float32)
    return torch.from_numpy(pixels).permute(2, 0, 1).div_(127.5).sub_(1)


class TryOnDataset(Dataset):
    def __init__(self, manifest, height, width, limit=None):
        manifest = Path(manifest).expanduser().resolve()
        with manifest.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not set(FIELDS).issubset(reader.fieldnames or ()):
                raise ValueError(f"{manifest} must contain the columns {', '.join(FIELDS)}.")
            self.items = []
            for row in reader:
                if any(not row[field] or not row[field].strip() for field in FIELDS):
                    raise ValueError(f"{manifest}:{reader.line_num} has an empty image path.")
                self.items.append({field: manifest.parent / row[field].strip() for field in FIELDS})
                if len(self.items) == limit:
                    break
        if not self.items:
            raise ValueError(f"No examples in {manifest}.")
        self.height = height
        self.width = width

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return {field: load_image(path, self.height, self.width) for field, path in self.items[index].items()}


class LatentTryOnDataset(Dataset):
    def __init__(self, latents, row_indices):
        self.latents = latents
        self.row_indices = row_indices

    def __len__(self):
        return len(self.row_indices)

    def __getitem__(self, index):
        return {
            field: self.latents[latent_index]
            for field, latent_index in zip(FIELDS, self.row_indices[index], strict=True)
        }


class FullBatchSampler(Sampler):
    """Fill batches from successive shuffled passes through the dataset."""

    def __init__(self, num_examples, batch_size, num_batches, generator):
        self.num_examples = num_examples
        self.batch_size = batch_size
        self.num_batches = num_batches
        self.generator = generator

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        examples = chain.from_iterable(
            torch.randperm(self.num_examples, generator=self.generator).tolist() for _ in repeat(None)
        )
        for _ in range(self.num_batches):
            yield list(islice(examples, self.batch_size))


def make_flow_inputs(target, num_timesteps, flow_shift):
    # Match SANA's logit-normal sampling and shifted discrete flow schedule.
    indices = (torch.randn(target.shape[0], device=target.device).sigmoid() * num_timesteps).long()
    sigmas = indices.float() / num_timesteps
    sigmas = flow_shift * sigmas / (1 + (flow_shift - 1) * sigmas)
    noise = torch.randn_like(target)
    noisy = torch.lerp(target, noise, sigmas[:, None, None, None])
    return noisy, (sigmas * num_timesteps).long(), noise - target


def collate_flow_batch(examples, num_timesteps, flow_shift):
    batch = default_collate(examples)
    noisy, timestep, flow_target = make_flow_inputs(batch.pop("target"), num_timesteps, flow_shift)
    return {**batch, "noisy": noisy, "timestep": timestep, "flow_target": flow_target}
