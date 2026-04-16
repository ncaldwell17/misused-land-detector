#!/usr/bin/env python3

import argparse
import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from PIL import Image

from utils import get_required_env, get_tiles_dir_for_ward

load_dotenv()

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
class CandidateTile:
    image_path: Path
    mask_path: Path
    features: TileFeatures
    score: float
    is_hard_negative: bool


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create all-black masks for selected unannotated tiles to add true negatives "
            "to SAM2 training data."
        )
    )
    parser.add_argument(
        "--ward-number",
        default=None,
        help="Ward number. Defaults to WARD_NUMBER from .env.",
    )
    parser.add_argument(
        "--negative-to-positive-ratio",
        type=float,
        default=0.5,
        help="Target negative:positive ratio. Default 0.5 means 1 negative per 2 positives.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for random fallback selection.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned selections without writing any mask files.",
    )
    parser.add_argument(
        "--manifest-name",
        default="negative_mask_selection.json",
        help="Output manifest filename under output/ward_<n>/tiles/.",
    )
    return parser.parse_args()


def _has_positive_pixels(mask_path: Path) -> bool:
    with Image.open(mask_path) as mask_img:
        mask = np.asarray(mask_img.convert("L"), dtype=np.uint8)
    return bool((mask > 127).any())


def _compute_features(image_path: Path) -> TileFeatures:
    with Image.open(image_path) as img:
        image = np.asarray(img.convert("RGB"), dtype=np.uint8)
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

    border_water = np.concatenate(
        [water[0, :], water[-1, :], water[:, 0], water[:, -1]]
    )
    border_water_frac = float(border_water.mean())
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


def _score_and_label_candidate(image_path: Path, mask_path: Path) -> CandidateTile:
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

    is_hard_negative = (
        (f.vegetation_frac >= 0.25 and f.water_frac <= 0.20)  # park-like
        or (f.water_frac >= 0.20 and f.bright_on_water_frac >= 0.0025)  # marina-like
        or (f.water_frac >= 0.25 and f.border_water_frac >= 0.25)  # lakefront-like
        or (f.water_frac <= 0.10 and f.gray_frac >= 0.25)  # dense residential-like
    )

    # Use max category score to prioritize strongest hard-negative candidates first.
    score = max(
        score_park,
        score_marina,
        score_lakefront,
        score_dense_residential,
    )

    return CandidateTile(
        image_path=image_path,
        mask_path=mask_path,
        features=f,
        score=score,
        is_hard_negative=is_hard_negative,
    )


def _write_black_mask(mask_path: Path, width: int, height: int) -> None:
    # Label semantics remain unchanged:
    # 0 (black) = background / not misused land.
    black = np.zeros((height, width), dtype=np.uint8)
    Image.fromarray(black, mode="L").save(mask_path)


def main() -> int:
    args = _parse_args()

    if args.negative_to_positive_ratio < 0:
        print("Error: --negative-to-positive-ratio must be >= 0.", file=sys.stderr)
        return 1

    try:
        ward_number = args.ward_number or get_required_env("WARD_NUMBER")
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    tile_dir = get_tiles_dir_for_ward(ward_number).resolve()
    if not tile_dir.exists():
        print(f"Error: tile directory does not exist: {tile_dir}", file=sys.stderr)
        return 1

    masks_dir = (tile_dir / "masks").resolve()
    masks_dir.mkdir(parents=True, exist_ok=True)

    tile_paths = sorted(
        p.resolve() for p in tile_dir.glob("tile_*.png") if p.is_file() and TILE_REGEX.match(p.name)
    )
    if not tile_paths:
        print(f"Error: no tile_{{x}}_{{y}}.png files found in {tile_dir}", file=sys.stderr)
        return 1

    positive_mask_count = 0
    existing_negative_mask_count = 0
    candidate_unannotated: list[tuple[Path, Path]] = []

    for tile_path in tile_paths:
        mask_path = (masks_dir / tile_path.name).resolve()
        if not mask_path.exists():
            candidate_unannotated.append((tile_path, mask_path))
            continue

        if _has_positive_pixels(mask_path):
            positive_mask_count += 1
        else:
            existing_negative_mask_count += 1

    target_negative_count = int(positive_mask_count * args.negative_to_positive_ratio)
    needed_new_negatives = max(0, target_negative_count - existing_negative_mask_count)

    print(f"Ward: {ward_number}")
    print(f"Tiles total: {len(tile_paths)}")
    print(f"Positive masks existing: {positive_mask_count}")
    print(f"Negative masks existing: {existing_negative_mask_count}")
    print(f"Target negatives (ratio={args.negative_to_positive_ratio:.3f}): {target_negative_count}")
    print(f"Additional negatives needed: {needed_new_negatives}")
    print(f"Unannotated candidate tiles: {len(candidate_unannotated)}")

    if needed_new_negatives == 0:
        print("No additional negative masks needed.")
        return 0

    if not candidate_unannotated:
        print("No unannotated tiles available for new negatives.", file=sys.stderr)
        return 1

    scored_candidates = [_score_and_label_candidate(img, mask) for img, mask in candidate_unannotated]
    hard_candidates = [c for c in scored_candidates if c.is_hard_negative]
    hard_candidates.sort(key=lambda c: c.score, reverse=True)

    selected: list[tuple[CandidateTile, str]] = []
    for c in hard_candidates[:needed_new_negatives]:
        selected.append((c, "hard"))

    remaining = needed_new_negatives - len(selected)
    if remaining > 0:
        hard_images = {c.image_path for c, _ in selected}
        random_pool = [c for c in scored_candidates if c.image_path not in hard_images]
        rng = random.Random(args.seed)
        rng.shuffle(random_pool)
        for c in random_pool[:remaining]:
            selected.append((c, "random"))

    if not selected:
        print("No tiles selected for negative mask creation.", file=sys.stderr)
        return 1
    if len(selected) < needed_new_negatives:
        print(
            f"Warning: selected {len(selected)} negatives but needed {needed_new_negatives}.",
            file=sys.stderr,
        )

    created_count = 0
    for candidate, reason in selected:
        if not args.dry_run:
            with Image.open(candidate.image_path) as img:
                width, height = img.size
            _write_black_mask(candidate.mask_path, width=width, height=height)
        created_count += 1
        print(f"Selected ({reason}): {candidate.image_path.name}")

    manifest_path = (tile_dir / args.manifest_name).resolve()
    manifest = {
        "ward_number": str(ward_number),
        "negative_to_positive_ratio": args.negative_to_positive_ratio,
        "seed": args.seed,
        "dry_run": bool(args.dry_run),
        "summary": {
            "tiles_total": len(tile_paths),
            "positive_masks_existing": positive_mask_count,
            "negative_masks_existing_before": existing_negative_mask_count,
            "target_negative_count": target_negative_count,
            "additional_negatives_needed": needed_new_negatives,
            "selected_count": created_count,
            "selected_hard_count": sum(1 for _, reason in selected if reason == "hard"),
            "selected_random_count": sum(1 for _, reason in selected if reason == "random"),
        },
        "selected": [
            {
                "image": str(candidate.image_path),
                "mask": str(candidate.mask_path),
                "selection_reason": reason,
                "score": round(candidate.score, 6),
                "features": {
                    "water_frac": round(candidate.features.water_frac, 6),
                    "vegetation_frac": round(candidate.features.vegetation_frac, 6),
                    "gray_frac": round(candidate.features.gray_frac, 6),
                    "bright_frac": round(candidate.features.bright_frac, 6),
                    "edge_density": round(candidate.features.edge_density, 6),
                    "border_water_frac": round(candidate.features.border_water_frac, 6),
                    "bright_on_water_frac": round(candidate.features.bright_on_water_frac, 6),
                },
            }
            for candidate, reason in selected
        ],
    }

    if args.dry_run:
        print(f"Dry run enabled; manifest not written to {manifest_path}")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(f"Wrote manifest: {manifest_path}")

    print(f"Created negative masks: {created_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
