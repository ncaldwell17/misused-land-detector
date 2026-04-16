#!/usr/bin/env python3

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from algorithms.sam.postprocessing import postprocess_mask, threshold_mask
from algorithms.sam.training.model import SAM2SegmentationModel


def _select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _resolve_path(project_root: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    return (project_root / path).resolve() if not path.is_absolute() else path.resolve()


def _load_manifest(path: Path) -> dict:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("Probe manifest must be a JSON object.")
    if "positive_val" not in data or "hard_negative" not in data:
        raise ValueError("Probe manifest must contain 'positive_val' and 'hard_negative'.")
    return data


def _collect_negatives(manifest: dict) -> list[tuple[str, str]]:
    hard = manifest["hard_negative"]
    categories = ["park", "marina", "lakefront", "dense_residential"]
    negatives: list[tuple[str, str]] = []
    for category in categories:
        entries = hard.get(category, [])
        if not isinstance(entries, list):
            raise ValueError(f"hard_negative.{category} must be a list.")
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("image"), str):
                raise ValueError(f"Invalid negative entry in category '{category}'.")
            negatives.append((category, entry["image"]))
    return negatives


def _run_model(
    model: SAM2SegmentationModel,
    device: torch.device,
    image_path: str,
) -> np.ndarray:
    image_rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    h, w = image_rgb.shape[:2]
    image_size = int(model.image_size)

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
        probs = torch.sigmoid(model(image_tensor))
        probs = F.interpolate(probs, size=(h, w), mode="bilinear", align_corners=False)
    probs_np = probs.squeeze().cpu().numpy()

    raw = threshold_mask(probs_np)
    post = postprocess_mask(raw)
    return post


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate SAM2 on a fixed probe set gate.")
    parser.add_argument(
        "--probe-set",
        default="algorithms/sam/training_data/probe_set.json",
        help="Probe set manifest path.",
    )
    parser.add_argument(
        "--model-name",
        default="sam2_hiera_tiny",
        help="SAM2 model name/config alias.",
    )
    parser.add_argument(
        "--base-checkpoint",
        default=None,
        help="Path to base checkpoint. Defaults to algorithms/sam/checkpoints/<model-name>.pt",
    )
    parser.add_argument(
        "--weights",
        default="algorithms/sam/checkpoints/finetuned/sam2_finetuned.pt",
        help="Fine-tuned weights path. Use 'none' to evaluate the base checkpoint without loading extra weights.",
    )
    parser.add_argument("--max-neg-any-post-rate", type=float, default=None)
    parser.add_argument("--max-neg-post-px-mean", type=float, default=None)
    parser.add_argument("--min-pos-post-iou-mean", type=float, default=None)
    parser.add_argument("--min-pos-post-recall-mean", type=float, default=None)
    parser.add_argument("--json-out", default=None, help="Optional output path for JSON metrics.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[3]
    probe_set_path = _resolve_path(project_root, args.probe_set)
    if not probe_set_path.exists():
        print(f"Error: probe set not found: {probe_set_path}", file=sys.stderr)
        print(
            "Hint: build one with `python -m algorithms.sam.training.build_probe_set`.",
            file=sys.stderr,
        )
        return 1

    base_checkpoint = args.base_checkpoint or f"algorithms/sam/checkpoints/{args.model_name}.pt"
    base_checkpoint_path = _resolve_path(project_root, base_checkpoint)
    if not base_checkpoint_path.exists():
        print(f"Error: base checkpoint not found: {base_checkpoint_path}", file=sys.stderr)
        return 1

    weights_path: Path | None = None
    if args.weights.strip().lower() != "none":
        weights_path = _resolve_path(project_root, args.weights)
        if not weights_path.exists():
            print(f"Error: weights not found: {weights_path}", file=sys.stderr)
            return 1

    try:
        manifest = _load_manifest(probe_set_path)
        positives = manifest["positive_val"]
        negatives = _collect_negatives(manifest)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not isinstance(positives, list) or not positives:
        print("Error: positive_val must be a non-empty list.", file=sys.stderr)
        return 1
    if not negatives:
        print("Error: hard-negative set is empty.", file=sys.stderr)
        return 1

    device = _select_device()
    print(f"Device: {device}")
    print(f"Probe set: {probe_set_path}")
    print(f"Model cfg: {args.model_name}")
    print(f"Base checkpoint: {base_checkpoint_path}")
    print(f"Weights: {weights_path if weights_path is not None else 'none (base only)'}")

    model = SAM2SegmentationModel(
        model_cfg=args.model_name,
        checkpoint_path=str(base_checkpoint_path),
        device=device,
    )
    if weights_path is not None:
        state_dict = torch.load(weights_path, map_location=device)
        model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    pos_ious: list[float] = []
    pos_recalls: list[float] = []
    for item in positives:
        if not isinstance(item, dict) or not isinstance(item.get("image"), str) or not isinstance(item.get("mask"), str):
            print("Error: invalid positive probe entry.", file=sys.stderr)
            return 1
        image_path = str(Path(item["image"]).resolve())
        mask_path = str(Path(item["mask"]).resolve())
        pred_mask = _run_model(model, device, image_path)
        gt_mask = (np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8) > 127).astype(np.uint8)

        intersection = np.logical_and(pred_mask == 1, gt_mask == 1).sum()
        union = np.logical_or(pred_mask == 1, gt_mask == 1).sum()
        iou = float(intersection / union) if union > 0 else 1.0
        pos_ious.append(iou)

        gt_positive = int((gt_mask == 1).sum())
        if gt_positive == 0:
            recall = 1.0
        else:
            tp = int(np.logical_and(pred_mask == 1, gt_mask == 1).sum())
            fn = gt_positive - tp
            recall = float(tp / max(tp + fn, 1))
        pos_recalls.append(recall)

    neg_positive_any = 0
    neg_px: list[int] = []
    by_category: dict[str, list[int]] = {}
    for category, image_path_raw in negatives:
        image_path = str(Path(image_path_raw).resolve())
        pred_mask = _run_model(model, device, image_path)
        positive_px = int(pred_mask.sum())
        neg_px.append(positive_px)
        by_category.setdefault(category, []).append(positive_px)
        if positive_px > 0:
            neg_positive_any += 1

    neg_any_post_rate = float(neg_positive_any / len(neg_px))
    neg_post_px_mean = float(sum(neg_px) / len(neg_px))
    pos_post_iou_mean = float(sum(pos_ious) / len(pos_ious))
    pos_post_recall_mean = float(sum(pos_recalls) / len(pos_recalls))

    metrics = {
        "probe_set": str(probe_set_path),
        "model_name": args.model_name,
        "base_checkpoint": str(base_checkpoint_path),
        "weights": str(weights_path) if weights_path is not None else None,
        "positive_count": len(pos_ious),
        "negative_count": len(neg_px),
        "neg_any_post_rate": neg_any_post_rate,
        "neg_post_px_mean": neg_post_px_mean,
        "pos_post_iou_mean": pos_post_iou_mean,
        "pos_post_recall_mean": pos_post_recall_mean,
        "neg_post_px_median": float(statistics.median(neg_px)),
        "category_breakdown": {
            category: {
                "count": len(values),
                "any_positive_rate": float(sum(1 for v in values if v > 0) / len(values)),
                "post_px_mean": float(sum(values) / len(values)),
            }
            for category, values in by_category.items()
        },
    }

    print("")
    print("Gate Metrics")
    print(f"  neg_any_post_rate: {neg_any_post_rate:.6f}")
    print(f"  neg_post_px_mean:  {neg_post_px_mean:.2f}")
    print(f"  pos_post_iou_mean: {pos_post_iou_mean:.6f}")
    print(f"  pos_post_recall_mean: {pos_post_recall_mean:.6f}")

    print("")
    print("Hard-Negative Breakdown")
    for category in ["park", "marina", "lakefront", "dense_residential"]:
        category_metrics = metrics["category_breakdown"].get(category)
        if category_metrics is None:
            continue
        print(
            f"  {category}: n={category_metrics['count']} "
            f"any_positive_rate={category_metrics['any_positive_rate']:.6f} "
            f"post_px_mean={category_metrics['post_px_mean']:.2f}"
        )

    failed: list[str] = []
    if args.max_neg_any_post_rate is not None and neg_any_post_rate > args.max_neg_any_post_rate:
        failed.append(
            f"neg_any_post_rate {neg_any_post_rate:.6f} > allowed {args.max_neg_any_post_rate:.6f}"
        )
    if args.max_neg_post_px_mean is not None and neg_post_px_mean > args.max_neg_post_px_mean:
        failed.append(
            f"neg_post_px_mean {neg_post_px_mean:.2f} > allowed {args.max_neg_post_px_mean:.2f}"
        )
    if args.min_pos_post_iou_mean is not None and pos_post_iou_mean < args.min_pos_post_iou_mean:
        failed.append(
            f"pos_post_iou_mean {pos_post_iou_mean:.6f} < required {args.min_pos_post_iou_mean:.6f}"
        )
    if args.min_pos_post_recall_mean is not None and pos_post_recall_mean < args.min_pos_post_recall_mean:
        failed.append(
            f"pos_post_recall_mean {pos_post_recall_mean:.6f} < required {args.min_pos_post_recall_mean:.6f}"
        )

    if args.json_out:
        json_out_path = _resolve_path(project_root, args.json_out)
        json_out_path.parent.mkdir(parents=True, exist_ok=True)
        json_out_path.write_text(json.dumps(metrics, indent=2))
        print(f"\nWrote JSON metrics: {json_out_path}")

    if failed:
        print("\nGate: FAIL")
        for reason in failed:
            print(f"  - {reason}")
        return 2

    print("\nGate: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
