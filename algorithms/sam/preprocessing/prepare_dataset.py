#!/usr/bin/env python3

import json
import re
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from PIL import Image

from utils import get_required_env, get_tiles_dir_for_ward

load_dotenv()

TILE_REGEX = re.compile(r"^tile_(\d+)_(\d+)\.png$")


def main() -> int:
    try:
        ward_number = get_required_env("WARD_NUMBER")
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    tile_dir = get_tiles_dir_for_ward(ward_number).resolve()
    if not tile_dir.exists():
        print(f"Error: tile directory does not exist: {tile_dir}", file=sys.stderr)
        return 1

    masks_dir = tile_dir / "masks"
    tile_paths = sorted(
        p.resolve() for p in tile_dir.glob("tile_*.png") if TILE_REGEX.match(p.name)
    )
    if not tile_paths:
        print(f"Error: no tile_{{x}}_{{y}}.png files found in {tile_dir}", file=sys.stderr)
        return 1

    paired: list[dict[str, str]] = []
    unpaired: list[Path] = []
    positive_pairs = 0
    negative_pairs = 0

    for tile_path in tile_paths:
        match = TILE_REGEX.match(tile_path.name)
        if match is None:
            continue
        tile_x = match.group(1)
        tile_y = match.group(2)
        mask_path = (masks_dir / f"tile_{tile_x}_{tile_y}.png").resolve()

        if mask_path.exists():
            with Image.open(mask_path) as mask_img:
                mask = np.asarray(mask_img.convert("L"), dtype=np.uint8)
            if (mask > 127).any():
                positive_pairs += 1
            else:
                negative_pairs += 1
            paired.append(
                {
                    "image": str(tile_path),
                    "mask": str(mask_path),
                }
            )
        else:
            unpaired.append(tile_path)

    print(f"Paired tiles: {len(paired)}")
    print(f"  Positive pairs: {positive_pairs}")
    print(f"  Negative pairs: {negative_pairs}")
    print(f"Unpaired tiles: {len(unpaired)}")

    dataset_path = (tile_dir / "dataset.json").resolve()
    dataset_path.write_text(json.dumps(paired, indent=2))
    print(f"Wrote dataset: {dataset_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
