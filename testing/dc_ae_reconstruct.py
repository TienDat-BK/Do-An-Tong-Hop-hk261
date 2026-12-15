"""Inspect image reconstruction using the DC-AE from the SANA VTON pipeline."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderDC
from PIL import Image, ImageDraw, ImageOps

from sana_vton.runtime import decode, encode, read_config, resolve_device, validate_image_size


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VTON_CONFIG = PROJECT_ROOT / "sana_vton/configs/sana_600m_512_vton.yaml"
OUTPUT_ROOT = PROJECT_ROOT / "sana_vton/outputs/dc_ae_reconstruction"


def parse_size(value):
    try:
        width_text, separator, height_text = value.lower().partition("x")
        width = int(width_text)
        height = int(height_text) if separator else width
        validate_image_size({"height": height, "width": width})
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use WIDTHxHEIGHT or a square size, in multiples of 32.") from error
    return width, height


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Input image")
    parser.add_argument("--size", type=parse_size, default=(512, 512), metavar="WIDTHxHEIGHT",
                        help="Target size after resize and center crop (default: 512x512)")
    parser.add_argument("--output-dir", type=Path, help="Folder for the reconstructed image and comparison")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Auto-detect CUDA when omitted")
    args = parser.parse_args()

    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        original_size = image.size
        prepared = ImageOps.fit(image, args.size, method=Image.Resampling.LANCZOS)
    pixels = torch.from_numpy(np.array(prepared, dtype=np.float32)).permute(2, 0, 1)[None].div_(255)

    device = resolve_device(args.device)
    checkpoint = read_config(VTON_CONFIG)["vae_model"]
    vae = AutoencoderDC.from_pretrained(checkpoint).to(device=device, dtype=torch.float32).eval()
    z = encode(vae, pixels.mul(2).sub(1), device)
    reconstructed = decode(vae, z).cpu().add_(1).mul_(0.5).clamp_(0, 1)
    difference = reconstructed - pixels
    mae = difference.abs().mean().item()
    mse = difference.square().mean().item()
    psnr = -10 * math.log10(mse) if mse else math.inf
    reconstructed_image = Image.fromarray(
        reconstructed[0].mul(255).round().to(torch.uint8).permute(1, 2, 0).numpy()
    )

    width, height = args.size
    output_dir = args.output_dir or OUTPUT_ROOT / f"{args.image.stem}-{width}x{height}"
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared.save(output_dir / "input.png")
    reconstructed_image.save(output_dir / "reconstruction.png")

    header = 28
    gap = 8
    comparison = Image.new("RGB", (2 * width + gap, height + header), "white")
    comparison.paste(prepared, (0, header))
    comparison.paste(reconstructed_image, (width + gap, header))
    labels = ImageDraw.Draw(comparison)
    labels.text((5, 6), "Resized and cropped input", fill="black")
    labels.text((width + gap + 5, 6), "DC-AE reconstruction", fill="black")
    comparison.save(output_dir / "comparison.png")

    print(f"DC-AE checkpoint: {checkpoint}")
    print(f"Device: {device} | dtype: {vae.dtype} | scaling factor: {vae.config.scaling_factor}")
    print(f"Original size: {original_size[0]}x{original_size[1]} | crop: {width}x{height}")
    print(f"Latent shape [B, C, H, W]: {tuple(z.shape)}")
    print(f"RGB MAE [0, 1]: {mae:.6f} | PSNR: {psnr:.2f} dB")
    print(f"Saved images: {output_dir}")


if __name__ == "__main__":
    main()
