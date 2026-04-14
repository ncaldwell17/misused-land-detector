#!/usr/bin/env python3

import os
from pathlib import Path

from dotenv import load_dotenv

from algorithms.sam.training.dataset import MisusedLandDataset

load_dotenv()


def main() -> int:
    project_root = Path(__file__).resolve().parents[3]
    dataset_dir = Path(
        os.getenv("TRAIN_DATASET_DIR", "algorithms/sam/training_data")
    )
    dataset_dir = (project_root / dataset_dir).resolve() if not dataset_dir.is_absolute() else dataset_dir
    train_json_path = (dataset_dir / "train.json").resolve()
    if not train_json_path.exists():
        print(f"Error: train.json not found: {train_json_path}")
        return 1

    dataset = MisusedLandDataset(str(train_json_path))
    print(f"Train JSON: {train_json_path}")
    print(f"Dataset length: {len(dataset)}")

    if len(dataset) == 0:
        print("Dataset is empty; no sample to inspect.")
        return 0

    first_item = dataset[0]
    image = first_item["image"]
    mask = first_item["mask"]

    print(f"Image shape: {image.shape}")
    print(f"Mask shape: {mask.shape}")
    print(f"Image min/max: {float(image.min()):.6f} / {float(image.max()):.6f}")
    print(f"Positive mask pixels: {int(mask.sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
