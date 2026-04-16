#!/usr/bin/env python3

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from algorithms.sam.postprocessing import mask_to_polygons, postprocess_mask, threshold_mask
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


def _binary_to_vis(mask: np.ndarray) -> np.ndarray:
    return (mask.astype(np.uint8) * 255)


def _save_triptych(image_rgb: np.ndarray, gt_mask: np.ndarray, pred_mask: np.ndarray, output_path: Path) -> None:
    h, w, _ = image_rgb.shape
    canvas = Image.new("RGB", (w * 3, h))
    canvas.paste(Image.fromarray(image_rgb.astype(np.uint8), mode="RGB"), (0, 0))
    canvas.paste(Image.fromarray(_binary_to_vis(gt_mask), mode="L").convert("RGB"), (w, 0))
    canvas.paste(Image.fromarray(_binary_to_vis(pred_mask), mode="L").convert("RGB"), (w * 2, 0))
    canvas.save(output_path)


def _sample_negatives(
    categories: dict[str, list[dict[str, object]]],
    total_needed: int,
    rng: random.Random,
) -> list[tuple[str, dict[str, object]]]:
    category_names = [c for c in ["park", "marina", "lakefront", "dense_residential"] if c in categories]
    pools: dict[str, list[dict[str, object]]] = {
        cat: list(entries) for cat, entries in categories.items() if cat in category_names
    }
    for cat in category_names:
        rng.shuffle(pools[cat])

    selected: list[tuple[str, dict[str, object]]] = []
    cycle = category_names.copy()
    cursor = 0

    while len(selected) < total_needed and cycle:
        cat = cycle[cursor % len(cycle)]
        if pools[cat]:
            selected.append((cat, pools[cat].pop()))
        else:
            cycle.remove(cat)
            cursor = 0
            continue
        cursor += 1

    return selected


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate stratified visual QA triptychs (image | ground-truth | prediction) "
            "from fixed probe positives and hard negatives."
        )
    )
    parser.add_argument("--probe-set", default="algorithms/sam/training_data/probe_set.json")
    parser.add_argument("--model-name", default="sam2_hiera_tiny")
    parser.add_argument("--base-checkpoint", default=None)
    parser.add_argument(
        "--weights",
        default="algorithms/sam/checkpoints/finetuned/sam2_finetuned.pt",
        help="Use 'none' for base model only.",
    )
    parser.add_argument("--total-samples", type=int, default=50)
    parser.add_argument(
        "--positive-samples",
        type=int,
        default=25,
        help="Number of positive val samples (remaining are hard negatives).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        default="algorithms/sam/checkpoints/finetuned/visual_qa",
    )
    args = parser.parse_args()

    if args.total_samples < 1:
        print("Error: --total-samples must be >= 1.", file=sys.stderr)
        return 1
    if args.positive_samples < 0:
        print("Error: --positive-samples must be >= 0.", file=sys.stderr)
        return 1
    if args.positive_samples > args.total_samples:
        print("Error: --positive-samples cannot exceed --total-samples.", file=sys.stderr)
        return 1

    project_root = Path(__file__).resolve().parents[3]
    probe_set_path = _resolve_path(project_root, args.probe_set)
    output_dir = _resolve_path(project_root, args.output_dir)
    base_checkpoint_path = _resolve_path(
        project_root,
        args.base_checkpoint or f"algorithms/sam/checkpoints/{args.model_name}.pt",
    )
    weights_path = None if args.weights.strip().lower() == "none" else _resolve_path(project_root, args.weights)

    if not probe_set_path.exists():
        print(f"Error: probe set not found: {probe_set_path}", file=sys.stderr)
        return 1
    if not base_checkpoint_path.exists():
        print(f"Error: base checkpoint not found: {base_checkpoint_path}", file=sys.stderr)
        return 1
    if weights_path is not None and not weights_path.exists():
        print(f"Error: weights not found: {weights_path}", file=sys.stderr)
        return 1

    manifest = json.loads(probe_set_path.read_text())
    positives = manifest.get("positive_val", [])
    hard_negative = manifest.get("hard_negative", {})
    if not isinstance(positives, list) or not isinstance(hard_negative, dict):
        print("Error: invalid probe set format.", file=sys.stderr)
        return 1

    rng = random.Random(args.seed)
    if len(positives) < args.positive_samples:
        print(
            f"Error: requested {args.positive_samples} positive samples but only {len(positives)} available.",
            file=sys.stderr,
        )
        return 1
    selected_positive = rng.sample(positives, args.positive_samples)

    neg_needed = args.total_samples - args.positive_samples
    category_entries = {
        cat: hard_negative.get(cat, [])
        for cat in ["park", "marina", "lakefront", "dense_residential"]
    }
    selected_negative = _sample_negatives(category_entries, total_needed=neg_needed, rng=rng)
    if len(selected_negative) < neg_needed:
        print(
            f"Error: requested {neg_needed} negatives but only {len(selected_negative)} available in probe set.",
            file=sys.stderr,
        )
        return 1

    samples: list[dict[str, object]] = []
    for item in selected_positive:
        if not isinstance(item, dict) or not isinstance(item.get("image"), str) or not isinstance(item.get("mask"), str):
            print("Error: invalid positive probe entry.", file=sys.stderr)
            return 1
        samples.append(
            {
                "kind": "positive",
                "category": "positive_val",
                "image": str(Path(item["image"]).resolve()),
                "mask": str(Path(item["mask"]).resolve()),
            }
        )
    for category, item in selected_negative:
        if not isinstance(item, dict) or not isinstance(item.get("image"), str):
            print(f"Error: invalid negative probe entry in category {category}.", file=sys.stderr)
            return 1
        samples.append(
            {
                "kind": "negative",
                "category": category,
                "image": str(Path(item["image"]).resolve()),
                "mask": None,
            }
        )

    rng.shuffle(samples)

    device = _select_device()
    model = SAM2SegmentationModel(
        model_cfg=args.model_name,
        checkpoint_path=str(base_checkpoint_path),
        device=device,
    )
    if weights_path is not None:
        state = torch.load(weights_path, map_location=device)
        model.load_state_dict(state)
    model.to(device)
    model.eval()
    image_size = int(model.image_size)

    output_dir.mkdir(parents=True, exist_ok=True)
    ious: list[float] = []
    recalls: list[float] = []
    negative_positive_px: list[int] = []
    by_category_count: dict[str, int] = {}

    with torch.no_grad():
        for idx, sample in enumerate(samples):
            image_path = Path(str(sample["image"])).resolve()
            with Image.open(image_path) as image_obj:
                image_rgb = np.asarray(image_obj.convert("RGB"), dtype=np.uint8)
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

            logits = model(image_tensor)
            probs = torch.sigmoid(logits)
            probs = F.interpolate(probs, size=(h, w), mode="bilinear", align_corners=False)
            probs_np = probs.squeeze().cpu().numpy()

            raw = threshold_mask(probs_np)
            clean = postprocess_mask(raw)
            polygons = mask_to_polygons(clean)

            pred_mask = np.zeros((h, w), dtype=np.uint8)
            for poly in polygons:
                pts = np.array(poly, dtype=np.int32)
                cv2.fillPoly(pred_mask, [pts], 1)

            if sample["kind"] == "positive":
                with Image.open(str(sample["mask"])) as mask_img:
                    gt_mask = (np.asarray(mask_img.convert("L"), dtype=np.uint8) > 127).astype(np.uint8)
                inter = np.logical_and(pred_mask == 1, gt_mask == 1).sum()
                union = np.logical_or(pred_mask == 1, gt_mask == 1).sum()
                iou = float(inter / union) if union > 0 else 1.0
                ious.append(iou)

                gt_positive = int((gt_mask == 1).sum())
                if gt_positive == 0:
                    recall = 1.0
                else:
                    tp = int(np.logical_and(pred_mask == 1, gt_mask == 1).sum())
                    recall = float(tp / gt_positive)
                recalls.append(recall)
            else:
                gt_mask = np.zeros((h, w), dtype=np.uint8)
                negative_positive_px.append(int(pred_mask.sum()))

            cat = str(sample["category"])
            by_category_count[cat] = by_category_count.get(cat, 0) + 1

            out_name = f"{idx:03d}_{sample['kind']}_{cat}_{image_path.name}"
            out_path = (output_dir / out_name).resolve()
            _save_triptych(image_rgb, gt_mask, pred_mask, out_path)

    summary = {
        "probe_set": str(probe_set_path),
        "model_name": args.model_name,
        "base_checkpoint": str(base_checkpoint_path),
        "weights": str(weights_path) if weights_path is not None else None,
        "total_samples": len(samples),
        "positive_samples": sum(1 for s in samples if s["kind"] == "positive"),
        "negative_samples": sum(1 for s in samples if s["kind"] == "negative"),
        "category_counts": by_category_count,
        "metrics": {
            "pos_post_iou_mean": float(sum(ious) / len(ious)) if ious else None,
            "pos_post_iou_median": float(statistics.median(ious)) if ious else None,
            "pos_post_recall_mean": float(sum(recalls) / len(recalls)) if recalls else None,
            "neg_any_post_rate": (
                float(sum(1 for v in negative_positive_px if v > 0) / len(negative_positive_px))
                if negative_positive_px
                else None
            ),
            "neg_post_px_mean": (
                float(sum(negative_positive_px) / len(negative_positive_px))
                if negative_positive_px
                else None
            ),
        },
    }

    summary_path = (output_dir / "qa_summary.json").resolve()
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"Visual QA directory: {output_dir}")
    print(f"Saved samples: {len(samples)}")
    print(f"Category counts: {by_category_count}")
    if summary["metrics"]["pos_post_iou_mean"] is not None:
        print(f"pos_post_iou_mean: {summary['metrics']['pos_post_iou_mean']:.6f}")
    if summary["metrics"]["pos_post_recall_mean"] is not None:
        print(f"pos_post_recall_mean: {summary['metrics']['pos_post_recall_mean']:.6f}")
    if summary["metrics"]["neg_any_post_rate"] is not None:
        print(f"neg_any_post_rate: {summary['metrics']['neg_any_post_rate']:.6f}")
    if summary["metrics"]["neg_post_px_mean"] is not None:
        print(f"neg_post_px_mean: {summary['metrics']['neg_post_px_mean']:.2f}")
    print(f"Wrote QA summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
