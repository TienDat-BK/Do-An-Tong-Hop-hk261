"""Reuse SANA's pretrained image path with joint attention over three image grids."""

from pathlib import Path

import torch
from diffusers import SanaTransformer2DModel
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

STREAMS = 3
LORA_SCOPES = ("attention", "denoiser")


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


class LoRAPointwiseConv(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        if base.kernel_size != (1, 1) or base.groups != 1:
            raise ValueError("LoRA requires a dense 1x1 convolution here.")
        self.base = base
        self.in_channels = base.in_channels
        self.scale = alpha / rank
        options = dict(bias=False, device=base.weight.device, dtype=torch.float32)
        self.lora_down = nn.Conv2d(
            base.in_channels, rank, 1, stride=base.stride, padding=base.padding, padding_mode=base.padding_mode, **options
        )
        self.lora_up = nn.Conv2d(rank, base.out_channels, 1, **options)
        nn.init.zeros_(self.lora_up.weight)

    @property
    def weight(self):
        return self.base.weight

    def forward(self, inputs):
        base_output = self.base(inputs)
        adapter_input = inputs if torch.is_autocast_enabled(inputs.device.type) else inputs.to(self.lora_down.weight.dtype)
        adapter_output = self.lora_up(self.lora_down(adapter_input))
        return (base_output + self.scale * adapter_output).to(base_output.dtype)


class LoRADepthwiseConv(nn.Module):
    def __init__(self, base, scale):
        super().__init__()
        channels = base.in_channels
        if base.out_channels != channels or base.groups != channels or base.padding_mode != "zeros":
            raise ValueError("Depthwise LoRA needs one input and one output per group with zero padding.")
        self.base = base
        self.scale = scale
        options = dict(groups=channels, bias=False, device=base.weight.device, dtype=torch.float32)
        self.lora_down = nn.Conv2d(channels, channels, base.kernel_size, **options)
        self.lora_up = nn.Conv2d(channels, channels, 1, **options)
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, inputs):
        # A depthwise group has one output, so its low-rank factorization has rank 1.
        delta = self.lora_up.weight * self.lora_down.weight
        weight = (self.base.weight + self.scale * delta).to(self.base.weight.dtype)
        return F.conv2d(
            inputs, weight, self.base.bias, self.base.stride, self.base.padding, self.base.dilation, self.base.groups,
        )


class FullAttentionProjection(nn.Linear):
    def __init__(self, projection):
        adapter = projection if isinstance(projection, LoRALinear) else None
        base = adapter.base if adapter is not None else projection
        super().__init__(base.in_features, base.out_features, bias=base.bias is not None, device="meta")
        self.compute_dtype = base.weight.dtype
        weight = base.weight.detach().float()
        if adapter is not None:
            weight = torch.addmm(
                weight, adapter.lora_up.weight.detach(), adapter.lora_down.weight.detach(), alpha=adapter.scale,
            )
        self.weight = nn.Parameter(weight)
        if base.bias is not None:
            self.bias = nn.Parameter(base.bias.detach().float())

    def forward(self, inputs):
        bias = self.bias.to(self.compute_dtype) if self.bias is not None else None
        return F.linear(inputs.to(self.compute_dtype), self.weight.to(self.compute_dtype), bias)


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


def add_denoiser_projection_lora(model, rank, alpha, *, include_depthwise=True):
    """Extend attention LoRA to the other linear and convolutional layers."""
    model.patch_embed.proj = LoRAPointwiseConv(model.patch_embed.proj, rank, alpha)
    for block in model.blocks:
        block.ff.conv_inverted = LoRAPointwiseConv(block.ff.conv_inverted, rank, alpha)
        block.ff.conv_point = LoRAPointwiseConv(block.ff.conv_point, rank, alpha)
    for name, layer in list(model.time_embed.named_modules()):
        if isinstance(layer, nn.Linear):
            parent, _, attribute = name.rpartition(".")
            setattr(model.time_embed.get_submodule(parent), attribute, LoRALinear(layer, rank, alpha))
    model.proj_out = LoRALinear(model.proj_out, rank, alpha)
    if include_depthwise:
        add_depthwise_lora(model, rank, alpha)


def add_depthwise_lora(model, rank, alpha):
    for block in model.blocks:
        block.ff.conv_depth = LoRADepthwiseConv(block.ff.conv_depth, scale=alpha / rank)


def set_trainable_attention(model):
    """Fine-tune self-attention weights directly, folding in existing attention LoRA."""
    model.requires_grad_(False)
    for block in model.blocks:
        attention = block.attn1
        attention.to_q = FullAttentionProjection(attention.to_q)
        attention.to_k = FullAttentionProjection(attention.to_k)
        attention.to_v = FullAttentionProjection(attention.to_v)
        attention.to_out[0] = FullAttentionProjection(attention.to_out[0])
        attention.float().requires_grad_(True)
    model.full_attention = True


def linear_attention_with_garment_share(attention, hidden_states, noisy_tokens, garment_tokens):
    """Run Diffusers SANA attention and reuse its Q, K and normalizer for the loss."""
    query = attention.to_q(hidden_states)
    key = attention.to_k(hidden_states)
    value = attention.to_v(hidden_states)
    if attention.norm_q is not None:
        query = attention.norm_q(query)
    if attention.norm_k is not None:
        key = attention.norm_k(key)

    heads = attention.heads
    query = query.transpose(1, 2).unflatten(1, (heads, -1)).relu().float()
    key = key.transpose(1, 2).unflatten(1, (heads, -1)).transpose(2, 3).relu().float()
    value = value.transpose(1, 2).unflatten(1, (heads, -1)).float()
    value = F.pad(value, (0, 0, 0, 1), value=1.0)
    weighted_values = (value @ key) @ query
    normalizer = weighted_values[:, :, -1:] + 1e-15

    # The first grid supplies output queries and the last grid supplies garment keys.
    garment_keys = key[:, :, -garment_tokens:].sum(dim=2, keepdim=True)
    garment_scores = garment_keys @ query[..., :noisy_tokens]
    garment_share = (garment_scores / normalizer[..., :noisy_tokens]).squeeze(2)

    output = (weighted_values[:, :, :-1] / normalizer).flatten(1, 2).transpose(1, 2)
    output = attention.to_out[1](attention.to_out[0](output.to(hidden_states.dtype)))
    if hidden_states.dtype == torch.float16:
        output = output.clip(-65504, 65504)
    return output, garment_share


class VTONBlock(nn.Module):
    def __init__(self, base_block):
        super().__init__()
        self.norm1 = base_block.norm1
        self.attn1 = base_block.attn1
        self.norm2 = base_block.norm2
        self.ff = base_block.ff
        self.scale_shift_table = base_block.scale_shift_table

    def forward(self, tokens, time_modulation, token_counts, grid_groups, training_attention_loss=False):
        batch, _, channels = tokens.shape
        modulation = (self.scale_shift_table + time_modulation.reshape(batch, 6, channels)).to(tokens.dtype)
        attn_shift, attn_scale, attn_gate, ff_shift, ff_scale, ff_gate = modulation.chunk(6, dim=1)

        attention_input = self.norm1(tokens) * (1 + attn_scale) + attn_shift
        # Preserve SANA's FP32 attention accumulation when the outer loop uses AMP.
        with torch.autocast(tokens.device.type, enabled=False):
            projection = self.attn1.to_q
            attention_input = attention_input.to(getattr(projection, "compute_dtype", projection.weight.dtype))
            if training_attention_loss:
                attention_output, garment_share = linear_attention_with_garment_share(
                    self.attn1, attention_input, token_counts[0], token_counts[-1]
                )
            else:
                attention_output = self.attn1(attention_input)
        tokens = tokens + attn_gate * attention_output.to(tokens.dtype)

        ff_input = self.norm2(tokens) * (1 + ff_scale) + ff_shift
        # Run the shared 2D Mix-FFN on each image, batching grids of the same size.
        if len(grid_groups) == 1:
            height, width = grid_groups[0][0]
            grids = ff_input.reshape(batch * STREAMS, height, width, channels).movedim(-1, 1)
            ff_output = self.ff(grids).movedim(1, -1).reshape_as(tokens)
        else:
            streams = ff_input.split(token_counts, dim=1)
            outputs = [None] * STREAMS
            for (height, width), indices in grid_groups:
                group = streams[indices[0]] if len(indices) == 1 else torch.cat([streams[i] for i in indices], dim=1)
                grids = group.reshape(batch * len(indices), height, width, channels).movedim(-1, 1)
                group_output = self.ff(grids).movedim(1, -1).reshape(batch, len(indices), height * width, channels)
                for index, output in zip(indices, group_output.unbind(1), strict=True):
                    outputs[index] = output
            ff_output = torch.cat(outputs, dim=1)
        tokens = tokens + ff_gate * ff_output
        return (tokens, garment_share) if training_attention_loss else tokens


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
        self.use_stream_embedding = True
        self.gradient_checkpointing = False

    def forward(self, noisy, timestep, person, garment, *, training_attention_loss=False, garment_attention_maps=None):
        """Predict velocity. Optionally fill a map keyed by selected zero-based block indices."""
        latents = (noisy, person, garment)
        if any(latent.ndim != 4 or latent.shape[:2] != noisy.shape[:2] for latent in latents):
            raise ValueError("Expected three latents [B, C, H, W] with matching batch and channel sizes.")
        batch, _, height, width = noisy.shape
        if timestep.shape != (batch,):
            raise ValueError("Expected one timestep per example.")

        by_size = {}
        for index, latent in enumerate(latents):
            by_size.setdefault(tuple(latent.shape[-2:]), []).append(index)
        grid_groups = tuple((size, tuple(indices)) for size, indices in by_size.items())
        token_counts = tuple(latent.shape[-2] * latent.shape[-1] for latent in latents)
        # Keep the sequence order noisy, person, garment even when their grids differ.
        if len(grid_groups) == 1:
            embedded = self.patch_embed(torch.stack(latents, dim=1).flatten(0, 1)).unflatten(0, (batch, STREAMS))
            if self.use_stream_embedding:
                embedded = embedded + self.stream_embedding.to(embedded.dtype)[None, :, None]
            tokens = embedded.flatten(1, 2)
        else:
            streams = [None] * STREAMS
            for _, indices in grid_groups:
                group = [latents[index] for index in indices]
                pixels = group[0] if len(group) == 1 else torch.stack(group, dim=1).flatten(0, 1)
                embedded = self.patch_embed(pixels).unflatten(0, (batch, len(indices)))
                if self.use_stream_embedding:
                    roles = self.stream_embedding[list(indices)].to(embedded.dtype)
                    embedded = embedded + roles[None, :, None]
                for index, stream in zip(indices, embedded.unbind(1), strict=True):
                    streams[index] = stream
            tokens = torch.cat(streams, dim=1)
        time_modulation, time_embedding = self.time_embed(
            timestep, batch_size=batch, hidden_dtype=tokens.dtype
        )

        garment_share_sum = 0
        for index, block in enumerate(self.blocks):
            capture = garment_attention_maps is not None and index in garment_attention_maps
            return_share = training_attention_loss or capture
            args = (tokens, time_modulation, token_counts, grid_groups, return_share)
            if self.training and self.gradient_checkpointing:
                block_output = checkpoint(block, *args, use_reentrant=False)
            else:
                block_output = block(*args)
            if return_share:
                tokens, garment_share = block_output
                if training_attention_loss:
                    garment_share_sum = garment_share_sum + garment_share
                if capture:
                    garment_attention_maps[index] = garment_share
            else:
                tokens = block_output

        target_tokens = tokens[:, :token_counts[0]]
        target_tokens = self.norm_out(target_tokens, time_embedding, self.scale_shift_table)
        velocity = self.proj_out(target_tokens).transpose(1, 2).reshape(batch, -1, height, width)
        return (velocity, garment_share_sum / len(self.blocks)) if training_attention_loss else velocity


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
    model.stream_embedding.requires_grad_(model.use_stream_embedding)
    for index in range(len(model.blocks) - count, len(model.blocks)):
        model.blocks[index].requires_grad_(True)
