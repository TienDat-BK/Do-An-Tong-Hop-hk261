"""Reuse SANA's pretrained image path with joint attention over three image grids."""

from pathlib import Path

import torch
from diffusers import SanaTransformer2DModel
from torch import nn
from torch.utils.checkpoint import checkpoint

STREAMS = 3


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.lora_down = nn.Linear(
            base.in_features, rank, bias=False, device=base.weight.device, dtype=torch.float32
        )
        self.lora_up = nn.Linear(
            rank, base.out_features, bias=False, device=base.weight.device, dtype=torch.float32
        )
        nn.init.zeros_(self.lora_up.weight)

    @property
    def weight(self):
        return self.base.weight

    def forward(self, inputs):
        base_output = self.base(inputs.to(self.base.weight.dtype))
        adapter_output = self.lora_up(self.lora_down(inputs.to(self.lora_down.weight.dtype)))
        return (base_output + self.scale * adapter_output).to(base_output.dtype)


def add_attention_lora(model, rank, alpha):
    if type(rank) is not int or rank < 1 or not 0 < alpha < float("inf"):
        raise ValueError("LoRA needs a positive integer rank and a finite positive alpha.")
    model.requires_grad_(False)
    for block in model.blocks:
        attention = block.attn1
        attention.to_q = LoRALinear(attention.to_q, rank, alpha)
        attention.to_k = LoRALinear(attention.to_k, rank, alpha)
        attention.to_v = LoRALinear(attention.to_v, rank, alpha)
        attention.to_out[0] = LoRALinear(attention.to_out[0], rank, alpha)


class VTONBlock(nn.Module):
    def __init__(self, base_block):
        super().__init__()
        self.norm1 = base_block.norm1
        self.attn1 = base_block.attn1
        self.norm2 = base_block.norm2
        self.ff = base_block.ff
        self.scale_shift_table = base_block.scale_shift_table

    def forward(self, tokens, time_modulation, height, width):
        batch, _, channels = tokens.shape
        modulation = (self.scale_shift_table + time_modulation.reshape(batch, 6, channels)).to(tokens.dtype)
        attn_shift, attn_scale, attn_gate, ff_shift, ff_scale, ff_gate = modulation.chunk(6, dim=1)

        attention_input = self.norm1(tokens) * (1 + attn_scale) + attn_shift
        # Preserve SANA's FP32 attention accumulation when the outer loop uses AMP.
        with torch.autocast(tokens.device.type, enabled=False):
            attention_output = self.attn1(attention_input.to(self.attn1.to_q.weight.dtype))
        tokens = tokens + attn_gate * attention_output.to(tokens.dtype)

        ff_input = self.norm2(tokens) * (1 + ff_scale) + ff_shift
        # Run the shared 2D Mix-FFN on each image independently.
        grids = ff_input.reshape(batch * STREAMS, height, width, channels).movedim(-1, 1)
        ff_output = self.ff(grids).movedim(1, -1).reshape_as(tokens)
        return tokens + ff_gate * ff_output


class SanaVTON(nn.Module):
    def __init__(self, base):
        super().__init__()
        if base.config.patch_size != 1 or base.config.interpolation_scale is not None:
            raise ValueError("Expected a SANA checkpoint with patch size 1 and NoPE.")
        if base.config.in_channels != base.config.out_channels:
            raise ValueError("Expected a velocity-only SANA checkpoint.")

        self.patch_embed = base.patch_embed
        self.time_embed = base.time_embed
        self.blocks = nn.ModuleList(VTONBlock(block) for block in base.transformer_blocks)
        self.norm_out = base.norm_out
        self.proj_out = base.proj_out
        self.scale_shift_table = base.scale_shift_table
        hidden_size = self.scale_shift_table.shape[-1]
        self.stream_embedding = nn.Parameter(torch.empty(STREAMS, hidden_size))
        nn.init.normal_(self.stream_embedding, std=0.02)
        self.gradient_checkpointing = False

    def forward(self, noisy, timestep, person, garment):
        if noisy.ndim != 4 or noisy.shape != person.shape or noisy.shape != garment.shape:
            raise ValueError("Expected three latents of identical shape [B, C, H, W].")
        batch, _, height, width = noisy.shape
        if timestep.shape != (batch,):
            raise ValueError("Expected one timestep per example.")

        # Keep all three grids in the same attention sequence for each example.
        latents = torch.stack((noisy, person, garment), dim=1).flatten(0, 1)
        embedded = self.patch_embed(latents).unflatten(0, (batch, STREAMS))
        tokens = (embedded + self.stream_embedding.to(embedded.dtype)[None, :, None]).flatten(1, 2)
        time_modulation, time_embedding = self.time_embed(
            timestep, batch_size=batch, hidden_dtype=tokens.dtype
        )

        for block in self.blocks:
            if self.training and self.gradient_checkpointing:
                tokens = checkpoint(block, tokens, time_modulation, height, width, use_reentrant=False)
            else:
                tokens = block(tokens, time_modulation, height, width)

        target_tokens = tokens[:, : height * width]
        target_tokens = self.norm_out(target_tokens, time_embedding, self.scale_shift_table)
        return self.proj_out(target_tokens).transpose(1, 2).reshape(batch, -1, height, width)


def load_base_model(checkpoint_id, native_checkpoint=None, *, variant=None, dtype=torch.float32):
    if native_checkpoint is None:
        base = SanaTransformer2DModel.from_pretrained(
            checkpoint_id, subfolder="transformer", variant=variant, torch_dtype=dtype
        )
        return SanaVTON(base)

    # Match NVlabs' SANA 1.0 600M conversion settings.
    base = SanaTransformer2DModel(
        in_channels=32, out_channels=32, num_layers=28,
        num_attention_heads=36, attention_head_dim=32,
        num_cross_attention_heads=16, cross_attention_head_dim=72, cross_attention_dim=1152,
        caption_channels=2304, mlp_ratio=2.5, attention_bias=False,
        sample_size=16, patch_size=1, norm_eps=1e-6,
    )
    model = SanaVTON(base)
    del base
    content = torch.load(Path(native_checkpoint), map_location="cpu", weights_only=True)
    load_native_weights(model, content.get("state_dict", content))
    return model.to(dtype=dtype)


def load_native_weights(model, source):
    """Map only the image path from the NVlabs SANA 1.0 .pth format."""
    converted = {"scale_shift_table": source["final_layer.scale_shift_table"]}
    for dst, src in {
        "patch_embed.proj": "x_embedder.proj",
        "time_embed.emb.timestep_embedder.linear_1": "t_embedder.mlp.0",
        "time_embed.emb.timestep_embedder.linear_2": "t_embedder.mlp.2",
        "time_embed.linear": "t_block.1",
        "proj_out": "final_layer.linear",
    }.items():
        for param in ("weight", "bias"):
            converted[f"{dst}.{param}"] = source[f"{src}.{param}"]

    for index in range(len(model.blocks)):
        prefix = f"blocks.{index}"
        converted[f"{prefix}.scale_shift_table"] = source[f"{prefix}.scale_shift_table"]
        qkv = source[f"{prefix}.attn.qkv.weight"].chunk(3)
        for name, weight in zip(("q", "k", "v"), qkv, strict=True):
            converted[f"{prefix}.attn1.to_{name}.weight"] = weight
        for dst, src in {
            "attn1.to_out.0.weight": "attn.proj.weight",
            "attn1.to_out.0.bias": "attn.proj.bias",
            "ff.conv_inverted.weight": "mlp.inverted_conv.conv.weight",
            "ff.conv_inverted.bias": "mlp.inverted_conv.conv.bias",
            "ff.conv_depth.weight": "mlp.depth_conv.conv.weight",
            "ff.conv_depth.bias": "mlp.depth_conv.conv.bias",
            "ff.conv_point.weight": "mlp.point_conv.conv.weight",
        }.items():
            converted[f"{prefix}.{dst}"] = source[f"{prefix}.{src}"]

    status = model.load_state_dict(converted, strict=False)
    if set(status.missing_keys) != {"stream_embedding"} or status.unexpected_keys:
        raise ValueError(f"Incompatible NVlabs checkpoint: {status}")


def set_trainable_blocks(model, count):
    if not 0 <= count <= len(model.blocks):
        raise ValueError(f"train_last_blocks must be between 0 and {len(model.blocks)}.")
    model.requires_grad_(False)
    model.stream_embedding.requires_grad_(True)
    for index in range(len(model.blocks) - count, len(model.blocks)):
        model.blocks[index].requires_grad_(True)
