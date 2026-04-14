#!/usr/bin/env python3

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage import measure

from algorithms import Detection
from algorithms.sam.training.model import SAM2SegmentationModel

# Contours smaller than this (in pixels²) are discarded as noise.
MIN_CONTOUR_AREA_PX2 = 1200.0
# Polygons are simplified with this tolerance (Douglas-Peucker, in pixels).
SIMPLIFY_TOLERANCE_PX = 3.0
# Aspect-ratio threshold: above this → surface_parking, else → vacant_lot.
PARKING_ASPECT_RATIO = 1.8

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

    checkpoint_path = Path(
        os.getenv("SAM2_CHECKPOINT", "algorithms/sam/checkpoints/sam2_hiera_small.pt")
    )
    model_cfg_name = (
        os.getenv("SAM2_MODEL_CFG", "sam2_hiera_small").strip() or "sam2_hiera_small"
    )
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


def _mask_to_polygons(mask: np.ndarray) -> list[list[list[float]]]:
    """Convert a binary mask to a list of simplified polygons via contour tracing."""
    contours = measure.find_contours(mask, level=0.5)
    polygons: list[list[list[float]]] = []

    for contour in contours:
        # find_contours returns (row, col) — flip to (x, y).
        xy = contour[:, ::-1]

        # Shoelace area for filtering small contours.
        x, y = xy[:, 0], xy[:, 1]
        area = 0.5 * abs(float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])))
        if area < MIN_CONTOUR_AREA_PX2:
            continue

        # Douglas-Peucker simplification via skimage.
        simplified = measure.approximate_polygon(xy, tolerance=SIMPLIFY_TOLERANCE_PX)
        if len(simplified) < 4:
            continue

        polygons.append([[float(pt[0]), float(pt[1])] for pt in simplified])

    return polygons


def _classify_polygon(polygon: list[list[float]]) -> str:
    """Heuristic label: rectangular shapes → surface_parking, else → vacant_lot."""
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    width = max(xs) - min(xs)
    height = max(ys) - min(ys)
    short = min(width, height)
    long = max(width, height)
    aspect = long / short if short > 0 else float("inf")

    if aspect <= PARKING_ASPECT_RATIO and len(polygon) <= 8:
        return "surface_parking"
    return "vacant_lot"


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
        pred_mask = (probs >= 0.5).to(torch.uint8).squeeze().cpu().numpy()

    polygons = _mask_to_polygons(pred_mask)

    detections: list[Detection] = []
    for polygon in polygons:
        label = _classify_polygon(polygon)
        detections.append({"label": label, "polygon": polygon})

    return detections
