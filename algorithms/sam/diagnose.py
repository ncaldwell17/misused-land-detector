#!/usr/bin/env python3
"""Quick diagnostic: inspect raw model probabilities on a few tiles.

Run from project root:
    python -m algorithms.sam.diagnose

Shows probability distribution stats BEFORE any post-processing,
so we can understand what the model is actually outputting.
"""

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from PIL import Image

load_dotenv()

# Ensure project root is importable
_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from algorithms.sam.postprocessing import postprocess_mask, threshold_mask
from algorithms.sam.training.model import SAM2SegmentationModel
from utils import get_required_env, list_tile_images_for_ward


def _select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main() -> int:
    project_root = Path(_PROJECT_ROOT)

    ward_number = get_required_env("WARD_NUMBER")
    model_name = os.getenv("SAM2_MODEL_NAME", "sam2_hiera_tiny").strip() or "sam2_hiera_tiny"
    checkpoint_path = (project_root / f"algorithms/sam/checkpoints/{model_name}.pt").resolve()
    finetuned_path = (project_root / "algorithms/sam/checkpoints/finetuned/sam2_finetuned.pt").resolve()
    model_cfg_name = os.getenv("SAM2_MODEL_CFG", model_name).strip() or model_name

    device = _select_device()
    print(f"Device: {device}")

    model = SAM2SegmentationModel(model_cfg=model_cfg_name, checkpoint_path=str(checkpoint_path), device=device)
    state_dict = torch.load(finetuned_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    image_size = int(model.image_size)
    tiles = list_tile_images_for_ward(ward_number)
    max_tiles = int(os.getenv("DIAG_MAX_TILES", "10"))

    # Sample evenly across tiles
    step = max(1, len(tiles) // max_tiles)
    sample_tiles = tiles[::step][:max_tiles]

    print(f"\nAnalyzing {len(sample_tiles)} tiles from ward {ward_number} ({len(tiles)} total)")
    print(f"Confidence threshold: {os.getenv('SAM_CONFIDENCE_THRESHOLD', '0.7')}")
    print("-" * 80)
    print(f"{'Tile':<30} {'Mean':>6} {'Max':>6} {'>0.5':>6} {'>0.7':>6} {'>0.9':>6} {'Raw px':>8} {'Post px':>8} {'Polys':>6}")
    print("-" * 80)

    with torch.no_grad():
        for tile_path in sample_tiles:
            image_rgb = np.asarray(Image.open(tile_path).convert("RGB"), dtype=np.uint8)
            h, w = image_rgb.shape[:2]

            image_tensor = (
                torch.from_numpy(image_rgb.astype(np.float32) / 255.0)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(device=device, dtype=torch.float32)
            )

            if image_tensor.shape[-1] != image_size or image_tensor.shape[-2] != image_size:
                image_tensor = F.interpolate(
                    image_tensor, size=(image_size, image_size),
                    mode="bilinear", align_corners=False,
                )

            logits = model(image_tensor)
            probs = torch.sigmoid(logits)
            probs = F.interpolate(probs, size=(h, w), mode="bilinear", align_corners=False)
            probs_np = probs.squeeze().cpu().numpy()

            total_px = probs_np.size
            mean_prob = probs_np.mean()
            max_prob = probs_np.max()
            pct_05 = (probs_np > 0.5).sum() / total_px * 100
            pct_07 = (probs_np > 0.7).sum() / total_px * 100
            pct_09 = (probs_np > 0.9).sum() / total_px * 100

            raw_mask = threshold_mask(probs_np)
            raw_positive = raw_mask.sum()
            post_mask = postprocess_mask(raw_mask)
            post_positive = post_mask.sum()

            from algorithms.sam.postprocessing import mask_to_polygons
            polys = mask_to_polygons(post_mask)

            print(
                f"{tile_path.name:<30} "
                f"{mean_prob:>5.3f} "
                f"{max_prob:>5.3f} "
                f"{pct_05:>5.1f}% "
                f"{pct_07:>5.1f}% "
                f"{pct_09:>5.1f}% "
                f"{raw_positive:>8} "
                f"{post_positive:>8} "
                f"{len(polys):>6}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
