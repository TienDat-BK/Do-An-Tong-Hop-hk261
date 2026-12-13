"""Shared configuration, DC-AE and checkpoint handling."""

from pathlib import Path

import torch
import yaml
from diffusers import AutoencoderDC

from .model import add_attention_lora, load_base_model


def read_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    validate_image_size(config)
    return config


def validate_image_size(config):
    if any(config[key] <= 0 or config[key] % 32 for key in ("height", "width")):
        raise ValueError("Image dimensions must be positive multiples of 32 for the DC-AE.")


def resolve_device(name):
    device = torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. On Colab, select a GPU runtime.")
    return device


def load_models(config, device):
    variant = config.get("checkpoint_variant")
    # Keep optimizer parameters in FP32 for the legacy full-block fine-tuning path.
    half_backbone = device.type == "cuda" and variant == "fp16" and "attention_lora" in config
    dtype = torch.float16 if half_backbone else torch.float32
    model = load_base_model(
        config["base_model"], config.get("native_checkpoint"), variant=variant, dtype=dtype
    ).to(device)
    if "attention_lora" in config:
        add_attention_lora(model, **config["attention_lora"])
    # Keep DC-AE in FP32. It runs without gradients and only once per batch or request.
    vae = AutoencoderDC.from_pretrained(config["vae_model"]).to(device).eval().requires_grad_(False)
    return model, vae


@torch.no_grad()
def encode(vae, pixels, device):
    pixels = pixels.to(device=device, dtype=vae.dtype, non_blocking=device.type == "cuda")
    return vae.encode(pixels).latent * vae.config.scaling_factor


@torch.no_grad()
def decode(vae, latents):
    return vae.decode(latents.to(vae.dtype) / vae.config.scaling_factor).sample


def save_training_weights(path, model, config, step):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".tmp")
    # The frozen role embeddings are randomly initialized and must match at inference.
    weights = {
        key: value.detach().cpu()
        for key, value in model.named_parameters()
        if value.requires_grad or key == "stream_embedding"
    }
    torch.save({"weights": weights, "config": config, "step": step}, pending)
    pending.replace(path)


def restore_training_weights(model, weights):
    model_keys = set(dict(model.named_parameters()))
    if "stream_embedding" not in weights or not weights.keys() <= model_keys:
        raise ValueError("Invalid SANA VTON checkpoint weights.")
    adapter_keys = {key for key in model_keys if key.endswith((".lora_down.weight", ".lora_up.weight"))}
    if adapter_keys and weights.keys() != adapter_keys | {"stream_embedding"}:
        raise ValueError("The checkpoint must contain every LoRA adapter and the role embeddings.")
    model.load_state_dict(weights, strict=False)
