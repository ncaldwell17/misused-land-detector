#!/usr/bin/env python3

import json
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from PIL import Image

from utils import get_required_env, get_tiles_dir_for_ward

load_dotenv()


def _get_int_env(name: str, default: int) -> int:
    raw = os.getenv(name, str(default)).strip() or str(default)
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Error: {name} must be an integer, got {raw!r}.") from exc


def _get_float_env(name: str, default: float) -> float:
    raw = os.getenv(name, str(default)).strip() or str(default)
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Error: {name} must be a float, got {raw!r}.") from exc


WARD_REGEX = re.compile(r"/output/ward_(\d+)/")


def _is_positive_mask(mask_path: Path) -> bool:
    with Image.open(mask_path) as mask_img:
        mask = np.asarray(mask_img.convert("L"), dtype=np.uint8)
    return bool((mask > 127).any())


def _extract_ward_from_image_path(image_path: str) -> str:
    normalized = image_path.replace("\\", "/")
    match = WARD_REGEX.search(normalized)
    if match is not None:
        return match.group(1)
    return "unknown"


def _count_by_ward_and_class(items: list[dict[str, str]]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for item in items:
        ward = _extract_ward_from_image_path(item["image"])
        cls = item["mask_class"]
        if ward not in counts:
            counts[ward] = {"positive": 0, "negative": 0, "total": 0}
        counts[ward][cls] += 1
        counts[ward]["total"] += 1
    return counts


def _print_ward_counts(prefix: str, counts: dict[str, dict[str, int]]) -> None:
    print(prefix)
    if not counts:
        print("  (none)")
        return
    for ward in sorted(counts.keys(), key=lambda w: int(w) if w.isdigit() else 10**9):
        ward_counts = counts[ward]
        print(
            f"  Ward {ward}: total={ward_counts['total']} "
            f"positive={ward_counts['positive']} negative={ward_counts['negative']}"
        )


def main() -> int:
    try:
        ward_number = get_required_env("WARD_NUMBER")
        seed = _get_int_env("SPLIT_RANDOM_SEED", 42)
        val_ratio = _get_float_env("VAL_SPLIT_RATIO", 0.2)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if not 0.0 <= val_ratio <= 1.0:
        print("Error: VAL_SPLIT_RATIO must be between 0 and 1.", file=sys.stderr)
        return 1

    tile_dir = get_tiles_dir_for_ward(ward_number).resolve()
    dataset_path = (tile_dir / "dataset.json").resolve()
    if not dataset_path.exists():
        print(f"Error: dataset.json does not exist: {dataset_path}", file=sys.stderr)
        return 1

    raw = json.loads(dataset_path.read_text())
    if not isinstance(raw, list):
        print("Error: dataset.json must contain a list.", file=sys.stderr)
        return 1

    dataset: list[dict[str, str]] = []
    for idx, item in enumerate(raw):
        if (
            not isinstance(item, dict)
            or "image" not in item
            or "mask" not in item
            or not isinstance(item["image"], str)
            or not isinstance(item["mask"], str)
        ):
            print(
                f"Error: dataset entry at index {idx} is invalid; expected object with string image/mask.",
                file=sys.stderr,
            )
            return 1
        image_path = Path(item["image"]).resolve()
        mask_path = Path(item["mask"]).resolve()
        if not image_path.exists():
            print(f"Error: image path does not exist: {image_path}", file=sys.stderr)
            return 1
        if not mask_path.exists():
            print(f"Error: mask path does not exist: {mask_path}", file=sys.stderr)
            return 1
        mask_class = "positive" if _is_positive_mask(mask_path) else "negative"
        dataset.append({"image": str(image_path), "mask": str(mask_path), "mask_class": mask_class})

    rng = random.Random(seed)
    positive_items = [item for item in dataset if item["mask_class"] == "positive"]
    negative_items = [item for item in dataset if item["mask_class"] == "negative"]

    rng.shuffle(positive_items)
    rng.shuffle(negative_items)

    val_positive_count = int(len(positive_items) * val_ratio)
    val_negative_count = int(len(negative_items) * val_ratio)

    val_set = positive_items[:val_positive_count] + negative_items[:val_negative_count]
    train_set = positive_items[val_positive_count:] + negative_items[val_negative_count:]

    rng.shuffle(train_set)
    rng.shuffle(val_set)

    train_set_out = [{"image": item["image"], "mask": item["mask"]} for item in train_set]
    val_set_out = [{"image": item["image"], "mask": item["mask"]} for item in val_set]

    train_path = (tile_dir / "train.json").resolve()
    val_path = (tile_dir / "val.json").resolve()
    train_path.write_text(json.dumps(train_set_out, indent=2))
    val_path.write_text(json.dumps(val_set_out, indent=2))

    full_counts = _count_by_ward_and_class(dataset)
    train_counts = _count_by_ward_and_class(train_set)
    val_counts = _count_by_ward_and_class(val_set)

    audit_path = (tile_dir / "split_audit.json").resolve()
    audit_payload = {
        "seed": seed,
        "val_ratio": val_ratio,
        "dataset_size": len(dataset),
        "class_totals": {
            "positive": len(positive_items),
            "negative": len(negative_items),
        },
        "split_totals": {
            "train": len(train_set_out),
            "val": len(val_set_out),
            "train_positive": sum(1 for item in train_set if item["mask_class"] == "positive"),
            "train_negative": sum(1 for item in train_set if item["mask_class"] == "negative"),
            "val_positive": sum(1 for item in val_set if item["mask_class"] == "positive"),
            "val_negative": sum(1 for item in val_set if item["mask_class"] == "negative"),
        },
        "ward_class_counts": {
            "full": full_counts,
            "train": train_counts,
            "val": val_counts,
        },
    }
    audit_path.write_text(json.dumps(audit_payload, indent=2))

    print(f"Dataset size: {len(dataset)}")
    print(f"Class totals: positive={len(positive_items)} negative={len(negative_items)}")
    print(
        "Train size: "
        f"{len(train_set_out)} "
        f"(positive={audit_payload['split_totals']['train_positive']} "
        f"negative={audit_payload['split_totals']['train_negative']})"
    )
    print(
        "Val size: "
        f"{len(val_set_out)} "
        f"(positive={audit_payload['split_totals']['val_positive']} "
        f"negative={audit_payload['split_totals']['val_negative']})"
    )
    _print_ward_counts("Full ward/class counts:", full_counts)
    _print_ward_counts("Train ward/class counts:", train_counts)
    _print_ward_counts("Val ward/class counts:", val_counts)
    print(f"Wrote train split: {train_path}")
    print(f"Wrote val split: {val_path}")
    print(f"Wrote split audit: {audit_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
