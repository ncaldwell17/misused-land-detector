#!/usr/bin/env python3
"""Build a zip file for Colab training from the dataset JSONs.

Reads train.json and val.json to discover all referenced image and mask files,
then bundles them alongside the JSONs into colab_data.zip, preserving the
directory structure relative to the project root.
"""

import json
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_DIR = PROJECT_ROOT / "algorithms" / "sam" / "training_data"
TRAIN_JSON = DATASET_DIR / "train.json"
VAL_JSON = DATASET_DIR / "val.json"
OUTPUT_ZIP = PROJECT_ROOT / "colab_data.zip"


def collect_paths(json_path: Path) -> list[Path]:
    data = json.loads(json_path.read_text())
    paths = []
    for entry in data:
        paths.append(Path(entry["image"]))
        paths.append(Path(entry["mask"]))
    return paths


def main() -> int:
    if not TRAIN_JSON.exists() or not VAL_JSON.exists():
        print(f"Error: expected {TRAIN_JSON} and {VAL_JSON}", file=sys.stderr)
        return 1

    referenced = collect_paths(TRAIN_JSON) + collect_paths(VAL_JSON)

    # Deduplicate and verify all files exist
    unique_files = sorted(set(referenced))
    missing = [p for p in unique_files if not p.exists()]
    if missing:
        print(f"Error: {len(missing)} referenced files not found:", file=sys.stderr)
        for p in missing[:10]:
            print(f"  {p}", file=sys.stderr)
        if len(missing) > 10:
            print(f"  ... and {len(missing) - 10} more", file=sys.stderr)
        return 1

    print(f"Train JSON: {TRAIN_JSON}")
    print(f"Val JSON:   {VAL_JSON}")
    print(f"Referenced files: {len(unique_files)}")

    with zipfile.ZipFile(OUTPUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        # Add the JSON files
        for json_path in (TRAIN_JSON, VAL_JSON):
            arcname = json_path.relative_to(PROJECT_ROOT)
            zf.write(json_path, arcname)

        # Add all referenced images and masks
        for filepath in unique_files:
            arcname = filepath.relative_to(PROJECT_ROOT)
            zf.write(filepath, arcname)

    size_mb = OUTPUT_ZIP.stat().st_size / (1024 * 1024)
    print(f"\nCreated {OUTPUT_ZIP}")
    print(f"Size: {size_mb:.1f} MB")
    print(f"Total entries: {len(unique_files) + 2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
