#!/usr/bin/env python3

import json
import os
import random
import sys
from pathlib import Path

from dotenv import load_dotenv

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
        dataset.append({"image": item["image"], "mask": item["mask"]})

    rng = random.Random(seed)
    rng.shuffle(dataset)

    val_count = int(len(dataset) * val_ratio)
    train_count = len(dataset) - val_count

    train_set = dataset[:train_count]
    val_set = dataset[train_count:]

    train_path = (tile_dir / "train.json").resolve()
    val_path = (tile_dir / "val.json").resolve()
    train_path.write_text(json.dumps(train_set, indent=2))
    val_path.write_text(json.dumps(val_set, indent=2))

    print(f"Dataset size: {len(dataset)}")
    print(f"Train size: {len(train_set)}")
    print(f"Val size: {len(val_set)}")
    print(f"Wrote train split: {train_path}")
    print(f"Wrote val split: {val_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
