#!/usr/bin/env python3

import argparse
import json
import random
import re
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

from utils import get_tiles_dir_for_ward

TILE_REGEX = re.compile(r"^tile_(\d+)_(\d+)\.png$")


@dataclass(frozen=True)
class TileFeatures:
    water_frac: float
    vegetation_frac: float
    gray_frac: float
    bright_frac: float
    edge_density: float
    border_water_frac: float
    bright_on_water_frac: float


@dataclass(frozen=True)
class NegativeCandidate:
    image: str
    features: TileFeatures
    score_park: float
    score_marina: float
    score_lakefront: float
    score_dense_residential: float


def _compute_features(image_path: Path) -> TileFeatures:
    image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    r = image[..., 0].astype(np.int16)
    g = image[..., 1].astype(np.int16)
    b = image[..., 2].astype(np.int16)
    mean = image.mean(axis=2).astype(np.float32)

    water = (b - g > 15) & (b - r > 20) & (b > 70)
    vegetation = (g - r > 12) & (g - b > 8) & (g > 55)
    gray = (np.abs(r - g) <= 12) & (np.abs(g - b) <= 12) & (mean > 70) & (mean < 220)
    bright = mean > 180

    gray_image = image.mean(axis=2).astype(np.float32)
    gx = np.abs(np.diff(gray_image, axis=1))
    gy = np.abs(np.diff(gray_image, axis=0))
    edge_density = float((gx > 20).mean() + (gy > 20).mean()) / 2.0

    border = np.concatenate(
        [
            water[0, :],
            water[-1, :],
            water[:, 0],
            water[:, -1],
        ]
    )
    border_water_frac = float(border.mean())
    bright_on_water_frac = float(np.logical_and(bright, water).mean())

    return TileFeatures(
        water_frac=float(water.mean()),
        vegetation_frac=float(vegetation.mean()),
        gray_frac=float(gray.mean()),
        bright_frac=float(bright.mean()),
        edge_density=edge_density,
        border_water_frac=border_water_frac,
        bright_on_water_frac=bright_on_water_frac,
    )


def _score_candidate(image_path: Path) -> NegativeCandidate:
    f = _compute_features(image_path)

    score_park = (
        2.2 * f.vegetation_frac
        - 1.5 * f.water_frac
        - 0.8 * f.gray_frac
        - 0.2 * f.bright_frac
    )
    score_marina = (
        1.8 * f.water_frac
        + 10.0 * f.bright_on_water_frac
        + 0.5 * f.edge_density
        + 0.2 * f.border_water_frac
    )
    score_lakefront = (
        1.8 * f.water_frac
        + 1.4 * f.border_water_frac
        - 8.0 * f.bright_on_water_frac
        - 0.2 * f.edge_density
    )
    score_dense_residential = (
        1.8 * f.gray_frac
        + 1.2 * f.edge_density
        + 0.6 * f.bright_frac
        - 2.0 * f.water_frac
        - 0.6 * f.vegetation_frac
    )

    return NegativeCandidate(
        image=str(image_path.resolve()),
        features=f,
        score_park=score_park,
        score_marina=score_marina,
        score_lakefront=score_lakefront,
        score_dense_residential=score_dense_residential,
    )


def _select_category(
    candidates: list[NegativeCandidate],
    used_images: set[str],
    quota: int,
    score_fn,
    preferred_predicate,
) -> list[NegativeCandidate]:
    available = [c for c in candidates if c.image not in used_images]
    preferred = [c for c in available if preferred_predicate(c)]
    preferred = sorted(preferred, key=score_fn, reverse=True)
    selected = preferred[:quota]

    if len(selected) < quota:
        already = {c.image for c in selected}
        fallback = [c for c in available if c.image not in already]
        fallback = sorted(fallback, key=score_fn, reverse=True)
        selected.extend(fallback[: quota - len(selected)])
    return selected


def _load_dataset_entries(dataset_dir: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    train_path = (dataset_dir / "train.json").resolve()
    val_path = (dataset_dir / "val.json").resolve()
    if not train_path.exists() or not val_path.exists():
        raise ValueError(f"Expected train.json and val.json in {dataset_dir}")

    train = json.loads(train_path.read_text())
    val = json.loads(val_path.read_text())
    if not isinstance(train, list) or not isinstance(val, list):
        raise ValueError("train.json and val.json must both contain a list of image/mask entries.")
    return train, val


def _is_positive_mask(mask_path: str) -> bool:
    mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
    return bool((mask > 127).any())


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a fixed probe set for SAM2 experiments.")
    parser.add_argument(
        "--dataset-dir",
        default="algorithms/sam/training_data",
        help="Directory containing train.json and val.json.",
    )
    parser.add_argument(
        "--ward-number",
        default="43",
        help="Ward used to source hard negative tiles.",
    )
    parser.add_argument(
        "--positive-count",
        type=int,
        default=120,
        help="Number of positive val samples in the probe set.",
    )
    parser.add_argument(
        "--negatives-per-category",
        type=int,
        default=30,
        help="Number of hard negatives per category (park/marina/lakefront/dense_residential).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic sampling.",
    )
    parser.add_argument(
        "--output",
        default="algorithms/sam/training_data/probe_set.json",
        help="Output path for the probe set manifest.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing probe manifest.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[3]
    dataset_dir = Path(args.dataset_dir)
    dataset_dir = (project_root / dataset_dir).resolve() if not dataset_dir.is_absolute() else dataset_dir.resolve()
    output_path = Path(args.output)
    output_path = (project_root / output_path).resolve() if not output_path.is_absolute() else output_path.resolve()

    if output_path.exists() and not args.force:
        print(
            f"Error: probe set already exists at {output_path}. Use --force to overwrite.",
            file=sys.stderr,
        )
        return 1

    rng = random.Random(args.seed)

    try:
        train_entries, val_entries = _load_dataset_entries(dataset_dir)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    positives = [e for e in val_entries if isinstance(e, dict) and "image" in e and "mask" in e and _is_positive_mask(e["mask"])]
    if len(positives) < args.positive_count:
        print(
            f"Error: requested {args.positive_count} positives but only found {len(positives)} in val.json.",
            file=sys.stderr,
        )
        return 1
    positive_probe = rng.sample(positives, args.positive_count)

    used_train_val_images = {
        str(Path(e["image"]).resolve())
        for e in train_entries + val_entries
        if isinstance(e, dict) and isinstance(e.get("image"), str)
    }

    tile_dir = get_tiles_dir_for_ward(str(args.ward_number)).resolve()
    if not tile_dir.exists():
        print(f"Error: tiles directory not found: {tile_dir}", file=sys.stderr)
        return 1

    all_tile_paths = sorted(
        p.resolve()
        for p in tile_dir.glob("tile_*.png")
        if p.is_file() and TILE_REGEX.match(p.name)
    )
    negative_tile_paths = [p for p in all_tile_paths if str(p) not in used_train_val_images]
    if not negative_tile_paths:
        print("Error: no candidate hard-negative tiles found after excluding train/val images.", file=sys.stderr)
        return 1

    print(f"Scoring hard-negative candidates: {len(negative_tile_paths)} tiles...")
    scored = [_score_candidate(path) for path in negative_tile_paths]
    used_images: set[str] = set()

    quota = max(1, int(args.negatives_per_category))

    park = _select_category(
        scored,
        used_images,
        quota,
        score_fn=lambda c: c.score_park,
        preferred_predicate=lambda c: c.features.vegetation_frac >= 0.25 and c.features.water_frac <= 0.20,
    )
    used_images.update(c.image for c in park)

    marina = _select_category(
        scored,
        used_images,
        quota,
        score_fn=lambda c: c.score_marina,
        preferred_predicate=lambda c: c.features.water_frac >= 0.20 and c.features.bright_on_water_frac >= 0.0025,
    )
    used_images.update(c.image for c in marina)

    lakefront = _select_category(
        scored,
        used_images,
        quota,
        score_fn=lambda c: c.score_lakefront,
        preferred_predicate=lambda c: c.features.water_frac >= 0.25 and c.features.border_water_frac >= 0.25,
    )
    used_images.update(c.image for c in lakefront)

    dense_residential = _select_category(
        scored,
        used_images,
        quota,
        score_fn=lambda c: c.score_dense_residential,
        preferred_predicate=lambda c: c.features.water_frac <= 0.10 and c.features.gray_frac >= 0.25,
    )
    used_images.update(c.image for c in dense_residential)

    def _serialize(c: NegativeCandidate) -> dict[str, object]:
        return {
            "image": c.image,
            "features": {
                "water_frac": round(c.features.water_frac, 6),
                "vegetation_frac": round(c.features.vegetation_frac, 6),
                "gray_frac": round(c.features.gray_frac, 6),
                "bright_frac": round(c.features.bright_frac, 6),
                "edge_density": round(c.features.edge_density, 6),
                "border_water_frac": round(c.features.border_water_frac, 6),
                "bright_on_water_frac": round(c.features.bright_on_water_frac, 6),
            },
        }

    manifest = {
        "version": 1,
        "created_utc": datetime.now(UTC).isoformat(),
        "seed": args.seed,
        "positive_val": [
            {
                "image": str(Path(e["image"]).resolve()),
                "mask": str(Path(e["mask"]).resolve()),
            }
            for e in positive_probe
        ],
        "hard_negative": {
            "ward_number": str(args.ward_number),
            "park": [_serialize(c) for c in park],
            "marina": [_serialize(c) for c in marina],
            "lakefront": [_serialize(c) for c in lakefront],
            "dense_residential": [_serialize(c) for c in dense_residential],
        },
        "summary": {
            "positive_val_count": len(positive_probe),
            "negatives_per_category": quota,
            "negative_total_count": len(park) + len(marina) + len(lakefront) + len(dense_residential),
            "candidate_negatives_scored": len(scored),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2))

    print(f"Wrote probe set: {output_path}")
    print(f"Positive val samples: {len(positive_probe)}")
    print(f"Hard negatives: park={len(park)} marina={len(marina)} lakefront={len(lakefront)} dense_residential={len(dense_residential)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
