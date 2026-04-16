#!/usr/bin/env python3

import argparse
import json
import os
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class RatioRun:
    ratio: float
    train_positive_count: int
    train_negative_count: int
    train_total: int
    dataset_dir: Path
    output_dir: Path
    metrics: dict | None


def _resolve_path(project_root: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    return (project_root / path).resolve() if not path.is_absolute() else path.resolve()


def _parse_ratios(raw: str) -> list[float]:
    ratios: list[float] = []
    for token in raw.split(","):
        text = token.strip()
        if not text:
            continue
        try:
            value = float(text)
        except ValueError as exc:
            raise ValueError(f"Invalid ratio value: {text!r}") from exc
        if value <= 0:
            raise ValueError(f"Ratio must be > 0, got {value}.")
        ratios.append(value)
    if not ratios:
        raise ValueError("At least one ratio is required.")
    return ratios


def _is_positive_mask(mask_path: Path) -> bool:
    with Image.open(mask_path) as mask_img:
        mask = np.asarray(mask_img.convert("L"), dtype=np.uint8)
    return bool((mask > 127).any())


def _ratio_slug(value: float) -> str:
    return f"{value:.2f}".replace(".", "p")


def _run_command(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> None:
    result = subprocess.run(cmd, cwd=str(cwd), env=env, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(cmd)}")


def _run_probe_eval(
    project_root: Path,
    *,
    probe_set: Path,
    model_name: str,
    base_checkpoint: Path,
    weights: Path,
    json_out: Path,
) -> dict:
    cmd = [
        sys.executable,
        "-m",
        "algorithms.sam.training.evaluate_probe_set",
        "--probe-set",
        str(probe_set),
        "--model-name",
        model_name,
        "--base-checkpoint",
        str(base_checkpoint),
        "--weights",
        str(weights),
        "--json-out",
        str(json_out),
    ]
    _run_command(cmd, cwd=project_root)
    return json.loads(json_out.read_text())


def _print_metrics(label: str, metrics: dict) -> None:
    print(
        f"{label}: "
        f"neg_any_post_rate={metrics['neg_any_post_rate']:.6f} "
        f"neg_post_px_mean={metrics['neg_post_px_mean']:.2f} "
        f"pos_post_iou_mean={metrics['pos_post_iou_mean']:.6f} "
        f"pos_post_recall_mean={metrics['pos_post_recall_mean']:.6f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run negative-ratio training ablations (BCE+Dice unchanged) and select the best "
            "tradeoff using probe-set metrics."
        )
    )
    parser.add_argument("--ratios", default="0.25,0.5,1.0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--model-name", default="sam2_hiera_tiny")
    parser.add_argument(
        "--dataset-dir",
        default="algorithms/sam/training_data",
        help="Directory containing merged train.json and val.json.",
    )
    parser.add_argument(
        "--probe-set",
        default="algorithms/sam/training_data/probe_set.json",
        help="Fixed probe set for evaluation gating.",
    )
    parser.add_argument(
        "--base-checkpoint",
        default=None,
        help="Base SAM2 checkpoint path. Defaults to algorithms/sam/checkpoints/<model-name>.pt",
    )
    parser.add_argument(
        "--baseline-weights",
        default="algorithms/sam/checkpoints/finetuned/sam2_finetuned.pt",
        help="Reference weights used to set the recall guardrail.",
    )
    parser.add_argument(
        "--output-root",
        default="algorithms/sam/checkpoints/ablations",
        help="Directory for ablation outputs and summary.",
    )
    parser.add_argument(
        "--min-neg-fpr-reduction-frac",
        type=float,
        default=0.40,
        help="Minimum required fractional reduction in neg_any_post_rate vs baseline (default 40%%).",
    )
    parser.add_argument(
        "--max-pos-recall-drop-frac",
        type=float,
        default=0.05,
        help="Maximum allowed relative drop in pos_post_recall_mean vs baseline (default 5%%).",
    )
    parser.add_argument(
        "--max-pos-iou-drop-frac",
        type=float,
        default=None,
        help="Optional maximum allowed relative drop in pos_post_iou_mean vs baseline.",
    )
    parser.add_argument(
        "--allow-acceptance-miss",
        action="store_true",
        help="Do not fail run when no ratio meets acceptance gates.",
    )
    parser.add_argument(
        "--skip-visual-qa",
        action="store_true",
        help="Skip post-selection stratified visual QA generation.",
    )
    parser.add_argument(
        "--visual-qa-samples",
        type=int,
        default=50,
        help="Total stratified visual QA samples for selected run.",
    )
    parser.add_argument(
        "--visual-qa-positive-samples",
        type=int,
        default=25,
        help="Positive samples within visual QA set (remaining are hard negatives).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepare subsets and print planned runs without training/eval.",
    )
    args = parser.parse_args()

    try:
        ratios = _parse_ratios(args.ratios)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not 0 <= args.min_neg_fpr_reduction_frac < 1:
        print("Error: --min-neg-fpr-reduction-frac must be in [0, 1).", file=sys.stderr)
        return 1
    if not 0 <= args.max_pos_recall_drop_frac < 1:
        print("Error: --max-pos-recall-drop-frac must be in [0, 1).", file=sys.stderr)
        return 1
    if args.max_pos_iou_drop_frac is not None and not 0 <= args.max_pos_iou_drop_frac < 1:
        print("Error: --max-pos-iou-drop-frac must be in [0, 1).", file=sys.stderr)
        return 1
    if args.visual_qa_samples < 1:
        print("Error: --visual-qa-samples must be >= 1.", file=sys.stderr)
        return 1
    if args.visual_qa_positive_samples < 0 or args.visual_qa_positive_samples > args.visual_qa_samples:
        print(
            "Error: --visual-qa-positive-samples must be between 0 and --visual-qa-samples.",
            file=sys.stderr,
        )
        return 1

    project_root = Path(__file__).resolve().parents[3]
    dataset_dir = _resolve_path(project_root, args.dataset_dir)
    probe_set = _resolve_path(project_root, args.probe_set)
    output_root = _resolve_path(project_root, args.output_root)
    base_checkpoint = _resolve_path(
        project_root,
        args.base_checkpoint or f"algorithms/sam/checkpoints/{args.model_name}.pt",
    )
    baseline_weights = _resolve_path(project_root, args.baseline_weights)

    train_json = (dataset_dir / "train.json").resolve()
    val_json = (dataset_dir / "val.json").resolve()
    if not train_json.exists() or not val_json.exists():
        print(f"Error: expected train/val JSON under {dataset_dir}", file=sys.stderr)
        return 1
    if not probe_set.exists():
        print(f"Error: probe set not found: {probe_set}", file=sys.stderr)
        return 1
    if not base_checkpoint.exists():
        print(f"Error: base checkpoint not found: {base_checkpoint}", file=sys.stderr)
        return 1
    if not baseline_weights.exists():
        fallback_candidates = [
            (project_root / "best_sam2_misused_land_finetuned.pt").resolve(),
            (project_root / "sam2_misused_land_finetuned.pt").resolve(),
        ]
        fallback = next((p for p in fallback_candidates if p.exists()), None)
        if fallback is None:
            print(f"Error: baseline weights not found: {baseline_weights}", file=sys.stderr)
            print(
                "Hint: pass --baseline-weights explicitly, or place best_sam2_misused_land_finetuned.pt in project root.",
                file=sys.stderr,
            )
            return 1
        baseline_weights = fallback
        print(f"Baseline weights fallback: {baseline_weights}")

    train_entries = json.loads(train_json.read_text())
    val_entries = json.loads(val_json.read_text())
    if not isinstance(train_entries, list) or not isinstance(val_entries, list):
        print("Error: train.json and val.json must be lists.", file=sys.stderr)
        return 1

    positive_train: list[dict[str, str]] = []
    negative_train: list[dict[str, str]] = []
    for idx, item in enumerate(train_entries):
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("image"), str)
            or not isinstance(item.get("mask"), str)
        ):
            print(f"Error: invalid train entry at index {idx}.", file=sys.stderr)
            return 1
        mask_path = Path(item["mask"]).resolve()
        if not mask_path.exists():
            print(f"Error: mask path not found: {mask_path}", file=sys.stderr)
            return 1
        if _is_positive_mask(mask_path):
            positive_train.append({"image": str(Path(item["image"]).resolve()), "mask": str(mask_path)})
        else:
            negative_train.append({"image": str(Path(item["image"]).resolve()), "mask": str(mask_path)})

    if not positive_train:
        print("Error: no positive training samples found.", file=sys.stderr)
        return 1
    if not negative_train:
        print(
            "Error: no negative training samples found. Run augment_negative_masks + split_dataset first.",
            file=sys.stderr,
        )
        return 1

    print(f"Model: {args.model_name}")
    print("Loss: BCE + Dice (from algorithms.sam.training.train, unchanged)")
    print(f"Train pool: positive={len(positive_train)} negative={len(negative_train)}")
    print(f"Ratios: {', '.join(f'{r:.2f}' for r in ratios)}")
    print(f"Epochs per run: {args.epochs}")
    print(f"Seed: {args.seed}")
    print(
        "Acceptance gates: "
        f"neg_fpr_reduction>={args.min_neg_fpr_reduction_frac:.2f}, "
        f"pos_recall_drop<={args.max_pos_recall_drop_frac:.2f}"
        + (
            f", pos_iou_drop<={args.max_pos_iou_drop_frac:.2f}"
            if args.max_pos_iou_drop_frac is not None
            else ""
        )
    )
    if args.skip_visual_qa:
        print("Visual QA: skipped")
    else:
        print(
            "Visual QA: "
            f"{args.visual_qa_samples} samples "
            f"({args.visual_qa_positive_samples} positive + "
            f"{args.visual_qa_samples - args.visual_qa_positive_samples} hard-negative)"
        )

    output_root.mkdir(parents=True, exist_ok=True)

    baseline_metrics_path = (output_root / "baseline_probe_metrics.json").resolve()
    if args.dry_run:
        print(f"[dry-run] Would evaluate baseline weights: {baseline_weights}")
        baseline_metrics = None
    else:
        baseline_metrics = _run_probe_eval(
            project_root,
            probe_set=probe_set,
            model_name=args.model_name,
            base_checkpoint=base_checkpoint,
            weights=baseline_weights,
            json_out=baseline_metrics_path,
        )
        _print_metrics("Baseline", baseline_metrics)

    runs: list[RatioRun] = []
    for ratio in ratios:
        ratio_slug = _ratio_slug(ratio)
        ratio_dir = (output_root / f"ratio_{ratio_slug}").resolve()
        ratio_dataset_dir = (ratio_dir / "dataset").resolve()
        ratio_ckpt_dir = (ratio_dir / "checkpoint").resolve()
        ratio_metrics_path = (ratio_dir / "probe_metrics.json").resolve()

        ratio_dataset_dir.mkdir(parents=True, exist_ok=True)
        ratio_ckpt_dir.mkdir(parents=True, exist_ok=True)

        target_negatives = min(len(negative_train), int(round(len(positive_train) * ratio)))
        ratio_rng = random.Random(args.seed + int(round(ratio * 10_000)))
        if target_negatives >= len(negative_train):
            sampled_negatives = list(negative_train)
        else:
            sampled_negatives = ratio_rng.sample(negative_train, target_negatives)

        subset = list(positive_train) + sampled_negatives
        ratio_rng.shuffle(subset)
        ratio_train_json = (ratio_dataset_dir / "train.json").resolve()
        ratio_val_json = (ratio_dataset_dir / "val.json").resolve()
        ratio_train_json.write_text(json.dumps(subset, indent=2))
        ratio_val_json.write_text(json.dumps(val_entries, indent=2))

        metrics: dict | None = None
        if args.dry_run:
            print(
                f"[dry-run] ratio={ratio:.2f} train_total={len(subset)} "
                f"(pos={len(positive_train)} neg={len(sampled_negatives)})"
            )
        else:
            env = os.environ.copy()
            env["TRAIN_DATASET_DIR"] = str(ratio_dataset_dir)
            env["TRAIN_OUTPUT_DIR"] = str(ratio_ckpt_dir)
            env["TRAIN_EPOCHS"] = str(args.epochs)
            env["SAM2_MODEL_NAME"] = args.model_name
            env["SAM2_MODEL_CFG"] = args.model_name
            env["SAM2_CHECKPOINT"] = str(base_checkpoint)
            if args.batch_size is not None:
                env["TRAIN_BATCH_SIZE"] = str(args.batch_size)
            if args.lr is not None:
                env["TRAIN_LR"] = str(args.lr)

            _run_command(
                [sys.executable, "-m", "algorithms.sam.training.train"],
                cwd=project_root,
                env=env,
            )
            run_weights = (ratio_ckpt_dir / "sam2_finetuned.pt").resolve()
            metrics = _run_probe_eval(
                project_root,
                probe_set=probe_set,
                model_name=args.model_name,
                base_checkpoint=base_checkpoint,
                weights=run_weights,
                json_out=ratio_metrics_path,
            )
            _print_metrics(f"Ratio {ratio:.2f}", metrics)

        runs.append(
            RatioRun(
                ratio=ratio,
                train_positive_count=len(positive_train),
                train_negative_count=len(sampled_negatives),
                train_total=len(subset),
                dataset_dir=ratio_dataset_dir,
                output_dir=ratio_ckpt_dir,
                metrics=metrics,
            )
        )

    summary = {
        "model_name": args.model_name,
        "seed": args.seed,
        "epochs": args.epochs,
        "ratios": ratios,
        "loss": "bce_plus_dice",
        "baseline": baseline_metrics,
        "acceptance_gates": {
            "min_neg_fpr_reduction_frac": args.min_neg_fpr_reduction_frac,
            "max_pos_recall_drop_frac": args.max_pos_recall_drop_frac,
            "max_pos_iou_drop_frac": args.max_pos_iou_drop_frac,
        },
        "runs": [
            {
                "ratio": run.ratio,
                "train_positive_count": run.train_positive_count,
                "train_negative_count": run.train_negative_count,
                "train_total": run.train_total,
                "dataset_dir": str(run.dataset_dir),
                "output_dir": str(run.output_dir),
                "metrics": run.metrics,
            }
            for run in runs
        ],
    }

    selected_run: RatioRun | None = None
    if not args.dry_run and baseline_metrics is not None:
        baseline_neg_fpr = float(baseline_metrics["neg_any_post_rate"])
        baseline_pos_recall = float(baseline_metrics["pos_post_recall_mean"])
        baseline_pos_iou = float(baseline_metrics["pos_post_iou_mean"])

        max_allowed_neg_fpr = baseline_neg_fpr * (1.0 - args.min_neg_fpr_reduction_frac)
        min_allowed_pos_recall = baseline_pos_recall * (1.0 - args.max_pos_recall_drop_frac)
        min_allowed_pos_iou = (
            baseline_pos_iou * (1.0 - args.max_pos_iou_drop_frac)
            if args.max_pos_iou_drop_frac is not None
            else None
        )

        eligible = []
        for run in runs:
            if run.metrics is None:
                continue
            run_neg_fpr = float(run.metrics["neg_any_post_rate"])
            run_pos_recall = float(run.metrics["pos_post_recall_mean"])
            run_pos_iou = float(run.metrics["pos_post_iou_mean"])
            if run_neg_fpr > max_allowed_neg_fpr:
                continue
            if run_pos_recall < min_allowed_pos_recall:
                continue
            if min_allowed_pos_iou is not None and run_pos_iou < min_allowed_pos_iou:
                continue
            eligible.append(run)

        if eligible:
            best = sorted(
                eligible,
                key=lambda run: (
                    float(run.metrics["neg_any_post_rate"]),
                    float(run.metrics["neg_post_px_mean"]),
                    -float(run.metrics["pos_post_recall_mean"]),
                    -float(run.metrics["pos_post_iou_mean"]),
                ),
            )[0]
            selection_reason = (
                "Best false-positive reduction among runs meeting acceptance gates."
            )
            acceptance_pass = True
        else:
            best = sorted(
                [run for run in runs if run.metrics is not None],
                key=lambda run: (
                    float(run.metrics["neg_any_post_rate"]),
                    float(run.metrics["neg_post_px_mean"]),
                    -float(run.metrics["pos_post_recall_mean"]),
                    -float(run.metrics["pos_post_iou_mean"]),
                ),
            )[0]
            selection_reason = (
                "No run met acceptance gates; selected best false-positive reduction fallback."
            )
            acceptance_pass = False

        summary["selection"] = {
            "chosen_ratio": best.ratio,
            "selection_reason": selection_reason,
            "acceptance_pass": acceptance_pass,
            "max_allowed_neg_any_post_rate": max_allowed_neg_fpr,
            "min_allowed_pos_post_recall_mean": min_allowed_pos_recall,
            "min_allowed_pos_post_iou_mean": min_allowed_pos_iou,
            "chosen_metrics": best.metrics,
        }
        print(f"Selected ratio: {best.ratio:.2f}")
        print(selection_reason)
        if acceptance_pass:
            print("Acceptance: PASS")
        else:
            print("Acceptance: FAIL")
        selected_run = best

    if not args.dry_run and selected_run is not None and not args.skip_visual_qa:
        visual_qa_dir = (selected_run.output_dir.parent / "visual_qa").resolve()
        selected_weights = (selected_run.output_dir / "sam2_finetuned.pt").resolve()
        _run_command(
            [
                sys.executable,
                "-m",
                "algorithms.sam.training.visual_qa_stratified",
                "--probe-set",
                str(probe_set),
                "--model-name",
                args.model_name,
                "--base-checkpoint",
                str(base_checkpoint),
                "--weights",
                str(selected_weights),
                "--total-samples",
                str(args.visual_qa_samples),
                "--positive-samples",
                str(args.visual_qa_positive_samples),
                "--output-dir",
                str(visual_qa_dir),
                "--seed",
                str(args.seed),
            ],
            cwd=project_root,
        )
        if "selection" in summary:
            summary["selection"]["visual_qa_dir"] = str(visual_qa_dir)
            summary["selection"]["visual_qa_samples"] = args.visual_qa_samples

    summary_path = (output_root / "ablation_summary.json").resolve()
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote ablation summary: {summary_path}")

    if (
        not args.dry_run
        and "selection" in summary
        and not summary["selection"]["acceptance_pass"]
        and not args.allow_acceptance_miss
    ):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
