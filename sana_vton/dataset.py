"""Read a manifest of aligned person, garment and target images."""

import csv
from itertools import chain, islice, repeat
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, Sampler, default_collate

FIELDS = ("person", "garment", "target")


def load_rgb_image(path, height, width):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    return ImageOps.pad(image, (width, height), method=Image.Resampling.LANCZOS, color="white")


def load_image(path, height, width):
    pixels = np.array(load_rgb_image(path, height, width), dtype=np.float32)
    return torch.from_numpy(pixels).permute(2, 0, 1).div_(127.5).sub_(1)


def load_edit_mask(path, height, width):
    with Image.open(path) as source:
        mask = ImageOps.exif_transpose(source).convert("L")
        mask = ImageOps.pad(mask, (width, height), method=Image.Resampling.NEAREST, color=0)
        pixels = np.array(mask, dtype=np.float32)
    return torch.from_numpy(pixels).unsqueeze(0).div_(255)


class TryOnDataset(Dataset):
    def __init__(
        self, manifest, height, width, limit=None, *, person_size=None, garment_size=None, require_edit_mask=False
    ):
        manifest = Path(manifest).expanduser().resolve()
        fields = (*FIELDS, "edit_mask") if require_edit_mask else FIELDS
        with manifest.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not set(fields).issubset(reader.fieldnames or ()):
                raise ValueError(f"{manifest} must contain the columns {', '.join(fields)}.")
            self.items = []
            for row in reader:
                if any(not row[field] or not row[field].strip() for field in fields):
                    raise ValueError(f"{manifest}:{reader.line_num} has an empty image path.")
                item = {field: manifest.parent / row[field].strip() for field in fields}
                if require_edit_mask and not item["edit_mask"].is_file():
                    raise FileNotFoundError(f"{manifest}:{reader.line_num} missing edit mask {item['edit_mask']}.")
                self.items.append(item)
                if len(self.items) == limit:
                    break
        if not self.items:
            raise ValueError(f"No examples in {manifest}.")
        target_size = (height, width)
        self.image_sizes = {
            "person": target_size if person_size is None else person_size,
            "garment": target_size if garment_size is None else garment_size,
            "target": target_size,
        }

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        example = {field: load_image(item[field], *self.image_sizes[field]) for field in FIELDS}
        if "edit_mask" in item:
            example["edit_mask"] = load_edit_mask(item["edit_mask"], *self.image_sizes["target"])
        return example


class LatentTryOnDataset(Dataset):
    def __init__(self, latent_banks, row_indices, edit_masks=None):
        self.latent_banks = latent_banks
        self.row_indices = row_indices
        self.edit_masks = edit_masks

    def __len__(self):
        return len(self.row_indices)

    def __getitem__(self, index):
        example = {
            field: self.latent_banks[size][latent_index]
            for field, (size, latent_index) in zip(FIELDS, self.row_indices[index], strict=True)
        }
        if self.edit_masks is not None:
            example["edit_mask"] = self.edit_masks[index]
        return example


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


def make_flow_inputs(target, num_timesteps, flow_shift, *, generator=None):
    # Match SANA's logit-normal sampling and shifted discrete flow schedule.
    indices = (torch.randn(target.shape[0], device=target.device, generator=generator).sigmoid() * num_timesteps).long()
    sigmas = indices.float() / num_timesteps
    sigmas = flow_shift * sigmas / (1 + (flow_shift - 1) * sigmas)
    noise = torch.randn(target.shape, device=target.device, dtype=target.dtype, generator=generator)
    noisy = torch.lerp(target, noise, sigmas[:, None, None, None])
    return noisy, (sigmas * num_timesteps).long(), noise - target


def collate_flow_batch(examples, num_timesteps, flow_shift):
    batch = default_collate(examples)
    noisy, timestep, flow_target = make_flow_inputs(batch.pop("target"), num_timesteps, flow_shift)
    return {**batch, "noisy": noisy, "timestep": timestep, "flow_target": flow_target}
