"""SCHP-LIP garment parsing shared by diagnostics and offline preprocessing."""

import os

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torch.nn import functional as F


PARSER_REPO = "yisol/IDM-VTON"
PARSER_FILE = "humanparsing/parsing_lip.onnx"
PARSER_REVISION = "585a32e74aee241cbc0d0cc3ab21392ca58c916a"
EDIT_LABELS = (5, 6, 7)  # SCHP LIP: Upper-clothes, Dress, Coat.


def load_parser(model_path=None, *, device="cpu", threads=None):
    try:
        import onnxruntime as ort
    except ImportError as error:
        raise SystemExit("Install the parser runtime with: python -m pip install onnxruntime") from error
    if model_path is None:
        model_path = hf_hub_download(PARSER_REPO, PARSER_FILE, revision=PARSER_REVISION)

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads if threads is not None else min(4, os.cpu_count() or 1)
    providers = ["CPUExecutionProvider"]
    if device == "cuda":
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("CUDA parsing needs an onnxruntime-gpu build compatible with PyTorch CUDA.")
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        providers.insert(0, ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}))
    session = ort.InferenceSession(str(model_path), sess_options=options, providers=providers)
    if device == "cuda" and "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError("ONNX Runtime could not initialize the CUDA provider.")
    return session


@torch.inference_mode()
def parse_clothing_mask(session, image, classes=EDIT_LABELS, *, device="cpu"):
    width, height = image.size
    side = max(width, height)
    left, top = (side - width) // 2, (side - height) // 2
    square = Image.new("RGB", (side, side))
    square.paste(image, (left, top))
    image_input = session.get_inputs()[0]
    input_h, input_w = image_input.shape[-2:]
    resized = square.resize((input_w, input_h), Image.Resampling.BILINEAR)
    # The IDM-VTON SCHP export expects BGR channels and ImageNet normalization.
    pixels = np.asarray(resized, dtype=np.float32)[..., ::-1] / 255
    pixels -= np.array([0.406, 0.456, 0.485], dtype=np.float32)
    pixels /= np.array([0.225, 0.224, 0.229], dtype=np.float32)
    feed = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])
    logits_output = session.get_outputs()[1].name  # Final parsing output in the IDM-VTON LIP export.
    logits, = session.run([logits_output], {image_input.name: feed})
    if logits.ndim != 4 or logits.shape[1] != 20:
        raise ValueError("Expected the IDM-VTON SCHP-LIP model with 20 parsing classes.")
    logits = F.interpolate(torch.from_numpy(logits).to(device), size=(side, side), mode="bilinear", align_corners=True)
    labels = logits[0, :, top:top + height, left:left + width].argmax(dim=0)
    return np.isin(labels.cpu().numpy(), classes)
