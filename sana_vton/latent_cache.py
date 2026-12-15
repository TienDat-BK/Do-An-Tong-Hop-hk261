"""Read the offline HDF5 latent and edit-mask cache into CPU tensors."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from .dataset import FIELDS
from .runtime import get_image_sizes


CACHE_VERSION = 1


def manifest_sha256(path):
    return hashlib.sha256(Path(path).expanduser().read_bytes()).hexdigest()


def image_sizes_json(config):
    return json.dumps(get_image_sizes(config), sort_keys=True)


class CachedLatentDataset(Dataset):
    def __init__(self, tensors):
        self.tensors = tensors

    def __len__(self):
        return self.tensors["target"].shape[0]

    def __getitem__(self, index):
        return {name: tensor[index] for name, tensor in self.tensors.items()}


def load_latent_cache(path, config, *, manifest=None, limit=None, require_edit_mask=False):
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive.")
    with h5py.File(Path(path).expanduser(), "r") as cache:
        if cache.attrs.get("format_version") != CACHE_VERSION:
            raise ValueError(f"Unsupported latent cache version in {path}.")
        if cache.attrs.get("vae_model") != str(config["vae_model"]):
            raise ValueError(f"The DC-AE in the latent cache does not match the config: {path}.")
        if cache.attrs.get("image_sizes") != image_sizes_json(config):
            raise ValueError(f"The image sizes in the latent cache do not match the config: {path}.")
        if manifest is not None and cache.attrs.get("manifest_sha256") != manifest_sha256(manifest):
            raise ValueError(f"The manifest does not match the latent cache: {path}.")

        stride = int(cache.attrs["spatial_compression_ratio"])
        channels = int(cache.attrs["latent_channels"])
        count = int(cache.attrs["num_examples"])
        if stride < 1 or channels < 1 or count < 1:
            raise ValueError(f"Invalid latent cache dimensions in {path}.")
        sizes = get_image_sizes(config)
        sizes["target"] = sizes["noisy"]
        tensors = {}
        for name in FIELDS:
            height, width = sizes[name]
            expected = (count, channels, height // stride, width // stride)
            field = cache.get(name)
            if field is None or field.shape != expected or field.dtype != np.dtype(np.float32):
                raise ValueError(f"Invalid {name} dataset in {path}. Expected float32 shape {expected}.")
            values = field[:limit]
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite {name} values in {path}.")
            tensors[name] = torch.from_numpy(values)

        if require_edit_mask:
            expected = (count, 1, *tensors["target"].shape[-2:])
            field = cache.get("edit_mask")
            if field is None or field.shape != expected or field.dtype != np.dtype(np.float32):
                raise ValueError(f"Attention loss requires float32 edit_mask of shape {expected} in {path}.")
            mask = field[:limit]
            if not ((mask >= 0) & (mask <= 1)).all():
                raise ValueError(f"Invalid edit mask values in {path}.")
            tensors["edit_mask"] = torch.from_numpy(mask)
            tensors["edit_mask_valid"] = tensors["edit_mask"].flatten(1).any(1)
    return CachedLatentDataset(tensors)
