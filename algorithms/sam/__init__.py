#!/usr/bin/env python3

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from algorithms import Detection
from algorithms.sam.postprocessing import (
    mask_to_polygons,
    postprocess_mask,
    threshold_mask,
)
from algorithms.sam.training.model import SAM2SegmentationModel

_model: SAM2SegmentationModel | None = None
_device: torch.device | None = None


def _select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _get_model() -> tuple[SAM2SegmentationModel, torch.device]:
    """Lazy-load the fine-tuned SAM2 model (once per process)."""
    global _model, _device

    if _model is not None and _device is not None:
        return _model, _device

    project_root = Path(__file__).resolve().parents[2]

    model_name = os.getenv("SAM2_MODEL_NAME", "sam2_hiera_tiny").strip() or "sam2_hiera_tiny"
    checkpoint_path = Path(
        os.getenv("SAM2_CHECKPOINT", f"algorithms/sam/checkpoints/{model_name}.pt")
    )
    model_cfg_name = os.getenv("SAM2_MODEL_CFG", model_name).strip() or model_name
    train_output_dir = Path(
        os.getenv("TRAIN_OUTPUT_DIR", "algorithms/sam/checkpoints/finetuned/")
    )

    checkpoint_path = (
        (project_root / checkpoint_path).resolve()
        if not checkpoint_path.is_absolute()
        else checkpoint_path
    )
    train_output_dir = (
        (project_root / train_output_dir).resolve()
        if not train_output_dir.is_absolute()
        else train_output_dir
    )
    finetuned_path = (train_output_dir / "sam2_finetuned.pt").resolve()

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Base SAM2 checkpoint not found: {checkpoint_path}")
    if not finetuned_path.exists():
        raise FileNotFoundError(f"Fine-tuned weights not found: {finetuned_path}")

    _device = _select_device()
    _model = SAM2SegmentationModel(
        model_cfg=model_cfg_name,
        checkpoint_path=str(checkpoint_path),
        device=_device,
    )
    state_dict = torch.load(finetuned_path, map_location=_device)
    _model.load_state_dict(state_dict)
    _model.to(_device)
    _model.eval()

    return _model, _device


def detect(image_path: str) -> list[Detection]:
    model, device = _get_model()
    image_size = int(model.image_size)

    image_rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    h, w = image_rgb.shape[:2]

    image_tensor = (
        torch.from_numpy(image_rgb.astype(np.float32) / 255.0)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=device, dtype=torch.float32)
    )

    if image_tensor.shape[-1] != image_size or image_tensor.shape[-2] != image_size:
        image_tensor = F.interpolate(
            image_tensor,
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False,
        )

    with torch.no_grad():
        logits = model(image_tensor)
        probs = torch.sigmoid(logits)
        probs = F.interpolate(
            probs, size=(h, w), mode="bilinear", align_corners=False
        )
        probs_np = probs.squeeze().cpu().numpy()

    raw_mask = threshold_mask(probs_np)
    pred_mask = postprocess_mask(raw_mask)
    polygons = mask_to_polygons(pred_mask)

    return [{"label": "misused_land", "polygon": p} for p in polygons]
