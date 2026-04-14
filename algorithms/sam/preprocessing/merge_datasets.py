#!/usr/bin/env python3

import json
import re
import sys
from pathlib import Path

from utils import get_tiles_dir_for_ward


def _discover_wards(output_dir: Path) -> list[str]:
    """Find all ward numbers that have train.json and val.json."""
    wards: list[str] = []
    if not output_dir.is_dir():
        return wards
    for child in sorted(output_dir.iterdir()):
        match = re.match(r"^ward_(\d+)$", child.name)
        if not match:
            continue
        ward = match.group(1)
        tile_dir = get_tiles_dir_for_ward(ward).resolve()
        if (tile_dir / "train.json").exists() and (tile_dir / "val.json").exists():
            wards.append(ward)
    return wards


def main() -> int:
    project_root = Path(__file__).resolve().parents[3]
    output_root = project_root / "output"

    wards = _discover_wards(output_root)
    if not wards:
        print("Error: no wards with training data (train.json/val.json) found.", file=sys.stderr)
        return 1

    print(f"Discovered wards with training data: {', '.join(wards)}")

    merged_train: list[dict[str, str]] = []
    merged_val: list[dict[str, str]] = []

    for ward in wards:
        tile_dir = get_tiles_dir_for_ward(ward).resolve()
        train_data = json.loads((tile_dir / "train.json").read_text())
        val_data = json.loads((tile_dir / "val.json").read_text())

        merged_train.extend(train_data)
        merged_val.extend(val_data)
        print(f"  Ward {ward}: {len(train_data)} train, {len(val_data)} val")

    output_dir = (project_root / "algorithms" / "sam" / "training_data").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_out = output_dir / "train.json"
    val_out = output_dir / "val.json"
    train_out.write_text(json.dumps(merged_train, indent=2))
    val_out.write_text(json.dumps(merged_val, indent=2))

    print(f"\nMerged total: {len(merged_train)} train, {len(merged_val)} val")
    print(f"Wrote: {train_out}")
    print(f"Wrote: {val_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
