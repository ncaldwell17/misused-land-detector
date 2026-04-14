#!/usr/bin/env python3

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from PIL import Image
import cv2
from scipy import ndimage

from algorithms.sam.training.model import SAM2SegmentationModel

load_dotenv()


def _select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _load_pairs(val_json_path: Path) -> list[dict[str, str]]:
    raw = json.loads(val_json_path.read_text())
    if not isinstance(raw, list):
        raise ValueError(f"Invalid val.json format: expected list, got {type(raw).__name__}")
    pairs: list[dict[str, str]] = []
    for idx, item in enumerate(raw):
        if (
            not isinstance(item, dict)
            or "image" not in item
            or "mask" not in item
            or not isinstance(item["image"], str)
            or not isinstance(item["mask"], str)
        ):
            raise ValueError(f"Invalid val entry at index {idx}.")
        pairs.append({"image": item["image"], "mask": item["mask"]})
    return pairs


def _binary_to_vis(mask: np.ndarray) -> np.ndarray:
    return (mask.astype(np.uint8) * 255)


def _save_triptych(image_rgb: np.ndarray, gt_mask: np.ndarray, pred_mask: np.ndarray, output_path: Path) -> None:
    h, w, _ = image_rgb.shape
    canvas = Image.new("RGB", (w * 3, h))

    image_panel = Image.fromarray(image_rgb.astype(np.uint8), mode="RGB")
    gt_panel = Image.fromarray(_binary_to_vis(gt_mask), mode="L").convert("RGB")
    pred_panel = Image.fromarray(_binary_to_vis(pred_mask), mode="L").convert("RGB")

    canvas.paste(image_panel, (0, 0))
    canvas.paste(gt_panel, (w, 0))
    canvas.paste(pred_panel, (w * 2, 0))
    canvas.save(output_path)


def main() -> int:
    project_root = Path(__file__).resolve().parents[3]

    try:
        model_name = os.getenv("SAM2_MODEL_NAME", "sam2_hiera_tiny").strip() or "sam2_hiera_tiny"
        checkpoint_path = Path(
            os.getenv("SAM2_CHECKPOINT", f"algorithms/sam/checkpoints/{model_name}.pt")
        )
        model_cfg_name = os.getenv("SAM2_MODEL_CFG", model_name).strip() or model_name
        train_output_dir = Path(
            os.getenv("TRAIN_OUTPUT_DIR", "algorithms/sam/checkpoints/finetuned/")
        )
        dataset_dir = Path(
            os.getenv("TRAIN_DATASET_DIR", "algorithms/sam/training_data")
        )
        max_samples = int(os.getenv("VIZ_MAX_SAMPLES", "5"))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    checkpoint_path = (project_root / checkpoint_path).resolve() if not checkpoint_path.is_absolute() else checkpoint_path
    train_output_dir = (project_root / train_output_dir).resolve() if not train_output_dir.is_absolute() else train_output_dir
    dataset_dir = (project_root / dataset_dir).resolve() if not dataset_dir.is_absolute() else dataset_dir
    finetuned_path = (train_output_dir / "sam2_finetuned.pt").resolve()
    viz_dir = (train_output_dir / "val_previews").resolve()
    viz_dir.mkdir(parents=True, exist_ok=True)

    if not checkpoint_path.exists():
        print(f"Error: base checkpoint not found: {checkpoint_path}", file=sys.stderr)
        return 1
    if not finetuned_path.exists():
        print(f"Error: fine-tuned weights not found: {finetuned_path}", file=sys.stderr)
        return 1

    val_json_path = (dataset_dir / "val.json").resolve()
    if not val_json_path.exists():
        print(f"Error: val.json not found: {val_json_path}", file=sys.stderr)
        return 1

    pairs = _load_pairs(val_json_path)
    if not pairs:
        print("val.json is empty; nothing to visualize.")
        return 0

    device = _select_device()
    print(f"Device: {device}")
    print(f"Loading model with cfg={model_cfg_name}")

    sam_model = SAM2SegmentationModel(
        model_cfg=model_cfg_name,
        checkpoint_path=str(checkpoint_path),
        device=device,
    )
    state_dict = torch.load(finetuned_path, map_location=device)
    sam_model.load_state_dict(state_dict)
    sam_model.to(device)
    sam_model.eval()

    image_size = int(os.getenv("VIZ_IMAGE_SIZE", sam_model.image_size))
    num_samples = min(max_samples, len(pairs))
    print(f"Visualizing {num_samples} sample(s) from {val_json_path}")

    import random
    random.shuffle(pairs)

    ious: list[float] = []

    with torch.no_grad():
        for idx, pair in enumerate(pairs[:num_samples]):
            image_path = Path(pair["image"]).resolve()
            mask_path = Path(pair["mask"]).resolve()

            image_rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
            gt_mask_u8 = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
            gt_mask = (gt_mask_u8 > 127).astype(np.uint8)

            h, w = image_rgb.shape[:2]
            image_tensor = torch.from_numpy(image_rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
            image_tensor = image_tensor.to(device=device, dtype=torch.float32)

            if image_tensor.shape[-1] != image_size or image_tensor.shape[-2] != image_size:
                image_tensor = F.interpolate(
                    image_tensor, size=(image_size, image_size), mode="bilinear", align_corners=False
                )

            logits = sam_model(image_tensor)
            probs = torch.sigmoid(logits)
            probs = F.interpolate(probs, size=(h, w), mode="bilinear", align_corners=False)
            raw_mask = (probs >= 0.5).to(torch.uint8).squeeze(0).squeeze(0).cpu().numpy()

            # Post-process: morphological close to bridge small gaps,
            # then fill holes to produce solid shapes.
            struct = ndimage.generate_binary_structure(2, 2)
            closed = ndimage.binary_closing(raw_mask, structure=struct, iterations=3).astype(np.uint8)
            filled = ndimage.binary_fill_holes(closed).astype(np.uint8)

            # Remove connected components smaller than min_area_px.
            # At zoom 18 / ~41.8°N, each pixel ≈ 0.6m × 0.6m ≈ 4 sq ft.
            sq_ft_per_px = 4.0
            min_area_sqft = float(os.getenv("VIZ_MIN_AREA_SQFT", "500"))
            min_area_px = int(min_area_sqft / sq_ft_per_px)

            labeled, num_features = ndimage.label(filled)
            pred_mask = np.zeros_like(filled)
            for comp_id in range(1, num_features + 1):
                component = (labeled == comp_id).astype(np.uint8)
                if component.sum() < min_area_px:
                    continue
                # Replace each blob with its minimum-area rotated rectangle
                contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    rect = cv2.minAreaRect(contour)
                    box = cv2.boxPoints(rect).astype(np.int32)
                    cv2.fillPoly(pred_mask, [box], 1)

            intersection = np.logical_and(pred_mask == 1, gt_mask == 1).sum()
            union = np.logical_or(pred_mask == 1, gt_mask == 1).sum()
            iou = float(intersection / union) if union > 0 else 0.0
            ious.append(iou)

            output_path = (viz_dir / f"{idx:02d}_{image_path.name}").resolve()
            _save_triptych(image_rgb, gt_mask, pred_mask, output_path)
            print(f"Saved: {output_path} | IoU={iou:.4f}")

    if ious:
        mean_iou = sum(ious) / len(ious)
        print(f"Mean IoU over {len(ious)} preview samples: {mean_iou:.4f}")
    print(f"Preview directory: {viz_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
