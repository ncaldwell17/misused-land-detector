#!/usr/bin/env python3

import os
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from torch.utils.data import DataLoader

from algorithms.sam.training.dataset import MisusedLandDataset
from algorithms.sam.training.model import SAM2SegmentationModel

load_dotenv()


def _select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main() -> int:
    project_root = Path(__file__).resolve().parents[3]

    checkpoint_path = Path(
        os.getenv("SAM2_CHECKPOINT", "algorithms/sam/checkpoints/sam2_hiera_small.pt")
    )
    model_cfg_name = os.getenv("SAM2_MODEL_CFG", "sam2_hiera_small").strip() or "sam2_hiera_small"
    train_output_dir = Path(
        os.getenv("TRAIN_OUTPUT_DIR", "algorithms/sam/checkpoints/finetuned/")
    )

    checkpoint_path = (project_root / checkpoint_path).resolve() if not checkpoint_path.is_absolute() else checkpoint_path
    train_output_dir = (project_root / train_output_dir).resolve() if not train_output_dir.is_absolute() else train_output_dir
    finetuned_path = (train_output_dir / "sam2_finetuned.pt").resolve()

    if not checkpoint_path.exists():
        print(f"Error: base SAM2 checkpoint not found: {checkpoint_path}", file=sys.stderr)
        return 1
    if not finetuned_path.exists():
        print(f"Error: fine-tuned weights not found: {finetuned_path}", file=sys.stderr)
        return 1

    dataset_dir = Path(
        os.getenv("TRAIN_DATASET_DIR", "algorithms/sam/training_data")
    )
    dataset_dir = (project_root / dataset_dir).resolve() if not dataset_dir.is_absolute() else dataset_dir
    val_json_path = (dataset_dir / "val.json").resolve()
    if not val_json_path.exists():
        print(f"Error: val.json not found: {val_json_path}", file=sys.stderr)
        return 1

    device = _select_device()
    print(f"Device: {device}")
    print(f"Model cfg: {model_cfg_name}")
    print(f"Base checkpoint: {checkpoint_path}")
    print(f"Fine-tuned weights: {finetuned_path}")

    try:
        sam_model = SAM2SegmentationModel(
            model_cfg=model_cfg_name,
            checkpoint_path=str(checkpoint_path),
            device=device,
        )
    except Exception as exc:
        print(f"Error creating model: {exc}", file=sys.stderr)
        return 1

    state_dict = torch.load(finetuned_path, map_location=device)
    sam_model.load_state_dict(state_dict)
    sam_model.to(device)
    sam_model.eval()

    val_dataset = MisusedLandDataset(str(val_json_path))
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    iou_scores: list[float] = []
    image_size = int(sam_model.image_size)

    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device=device, dtype=torch.float32)  # [B,H,W,3]
            masks = batch["mask"].to(device=device, dtype=torch.float32)  # [B,H,W]

            images = images.permute(0, 3, 1, 2)  # [B,3,H,W]
            masks = masks.unsqueeze(1)  # [B,1,H,W]

            if images.shape[-1] != image_size or images.shape[-2] != image_size:
                images = F.interpolate(images, size=(image_size, image_size), mode="bilinear", align_corners=False)
            if masks.shape[-1] != image_size or masks.shape[-2] != image_size:
                masks = F.interpolate(masks, size=(image_size, image_size), mode="nearest")

            logits = sam_model(images)
            probs = torch.sigmoid(logits)
            preds = probs >= 0.5
            target = masks >= 0.5

            # Skip samples with both pred and target empty to avoid undefined IoU.
            if not preds.any() and not target.any():
                continue

            intersection = torch.logical_and(preds, target).sum().item()
            union = torch.logical_or(preds, target).sum().item()
            if union == 0:
                continue
            iou_scores.append(float(intersection / union))

    if not iou_scores:
        print("Evaluated samples: 0")
        print("Mean IoU: n/a")
        print("Median IoU: n/a")
        return 0

    mean_iou = sum(iou_scores) / len(iou_scores)
    median_iou = statistics.median(iou_scores)

    print(f"Evaluated samples: {len(iou_scores)}")
    print(f"Mean IoU: {mean_iou:.6f}")
    print(f"Median IoU: {median_iou:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
