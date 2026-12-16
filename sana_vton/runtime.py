"""Shared configuration, DC-AE and checkpoint handling."""

from pathlib import Path

import torch
import yaml
from diffusers import AutoencoderDC

from .model import (
    LORA_SCOPES,
    add_attention_lora,
    add_denoiser_projection_lora,
    load_base_model,
    set_trainable_attention,
)

IMAGE_STREAMS = ("noisy", "person", "garment")


def read_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    get_image_sizes(config)
    return config


def validate_image_size(config):
    dimensions = (config.get("height"), config.get("width"))
    if any(type(size) is not int or size <= 0 or size % 32 for size in dimensions):
        raise ValueError("Image dimensions must be positive multiples of 32 for the DC-AE.")


def get_image_sizes(config):
    """Return the (height, width) of each stream, including legacy shared-size configs."""
    configured = config.get("image_sizes", dict.fromkeys(IMAGE_STREAMS, config))
    if not isinstance(configured, dict) or configured.keys() != set(IMAGE_STREAMS):
        raise ValueError("image_sizes must define noisy, person and garment.")
    sizes = {}
    for stream, dimensions in configured.items():
        if not isinstance(dimensions, dict):
            raise ValueError(f"image_sizes.{stream} must specify height and width.")
        validate_image_size(dimensions)
        sizes[stream] = (dimensions["height"], dimensions["width"])
    return sizes


def set_image_sizes(config, sizes):
    config["image_sizes"] = {
        stream: {"height": height, "width": width} for stream, (height, width) in sizes.items()
    }
    config.pop("height", None)
    config.pop("width", None)


def resolve_device(name):
    device = torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. On Colab, select a GPU runtime.")
    return device


def load_denoiser(config, device):
    variant = config.get("checkpoint_variant")
    full_attention = config.get("full_attention", False)
    lora_scope = config.get("lora_scope", "attention")
    if lora_scope not in LORA_SCOPES:
        raise ValueError(f"lora_scope must be one of {', '.join(LORA_SCOPES)}.")
    if config.get("lora_depthwise", False) and lora_scope != "denoiser":
        raise ValueError("Depthwise LoRA requires the denoiser LoRA scope.")
    if lora_scope == "denoiser" and "attention_lora" not in config:
        raise ValueError("Denoiser LoRA needs rank and alpha in the attention_lora config.")
    if full_attention and "attention_lora" in config:
        raise ValueError("Full attention training and attention LoRA are separate initialization modes.")
    # Keep optimizer parameters in FP32 for the legacy full-block fine-tuning path.
    half_backbone = device.type == "cuda" and variant == "fp16" and (full_attention or "attention_lora" in config)
    dtype = torch.float16 if half_backbone else torch.float32
    model = load_base_model(
        config["base_model"], config.get("native_checkpoint"), variant=variant, dtype=dtype
    ).to(device)
    model.use_stream_embedding = config.get("use_stream_embedding", True)
    if not model.use_stream_embedding:
        model.stream_embedding.requires_grad_(False)
    if full_attention:
        set_trainable_attention(model)
    elif "attention_lora" in config:
        add_attention_lora(model, **config["attention_lora"])
        if lora_scope == "denoiser":
            # Checkpoints made before depthwise LoRA need their original adapter layout.
            add_denoiser_projection_lora(
                model, **config["attention_lora"], include_depthwise=config.get("lora_depthwise", False),
            )
        if model.use_stream_embedding and config.get("train_stream_embedding", False):
            # Keep optimizer parameters in FP32 for AMP gradient unscaling.
            model.stream_embedding = torch.nn.Parameter(model.stream_embedding.detach().float())
    return model


def load_vae(config, device):
    return AutoencoderDC.from_pretrained(config["vae_model"]).to(device, dtype=torch.float32).eval().requires_grad_(False)


def load_models(config, device):
    return load_denoiser(config, device), load_vae(config, device)


@torch.no_grad()
def encode(vae, pixels, device):
    pixels = pixels.to(device=device, dtype=vae.dtype, non_blocking=device.type == "cuda")
    return vae.encode(pixels).latent * vae.config.scaling_factor


@torch.no_grad()
def decode(vae, latents):
    return vae.decode(latents.to(vae.dtype) / vae.config.scaling_factor).sample


def save_training_weights(path, model, config, step, *, loss_history=None, validation_history=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".tmp")
    # Save the role embeddings even when the optimizer leaves them frozen.
    weights = {
        key: value.detach().cpu()
        for key, value in model.named_parameters()
        if value.requires_grad or key == "stream_embedding"
    }
    saved_config = dict(config)
    set_image_sizes(saved_config, get_image_sizes(config))
    checkpoint = {"weights": weights, "config": saved_config, "step": step}
    if loss_history is not None:
        checkpoint["loss_history"] = loss_history
    if validation_history is not None:
        checkpoint["validation_history"] = validation_history
    torch.save(checkpoint, pending)
    pending.replace(path)


def restore_training_weights(model, weights):
    parameters = dict(model.named_parameters())
    if "stream_embedding" not in weights or not weights.keys() <= parameters.keys():
        raise ValueError("Invalid SANA VTON checkpoint weights.")
    adapter_keys = {key for key in parameters if key.endswith((".lora_down.weight", ".lora_up.weight"))}
    if adapter_keys and weights.keys() != adapter_keys | {"stream_embedding"}:
        raise ValueError("The checkpoint must contain every LoRA adapter and the role embeddings.")
    if getattr(model, "full_attention", False):
        attention_keys = {key for key in parameters if key.startswith("blocks.") and ".attn1." in key}
        if weights.keys() != attention_keys | {"stream_embedding"}:
            raise ValueError("The checkpoint must contain every trainable attention weight and the role embeddings.")
    model.load_state_dict(weights, strict=False)
