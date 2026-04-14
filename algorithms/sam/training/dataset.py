#!/usr/bin/env python3

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class MisusedLandDataset(Dataset):
    def __init__(self, json_path: str, transform: Callable[[dict[str, np.ndarray]], Any] | None = None, image_size: int | None = None):
        self.json_path = Path(json_path).resolve()
        self.transform = transform
        self.image_size = image_size

        raw = json.loads(self.json_path.read_text())
        if not isinstance(raw, list):
            raise ValueError(f"Dataset JSON must be a list: {self.json_path}")

        self.pairs: list[dict[str, str]] = []
        for idx, item in enumerate(raw):
            if (
                not isinstance(item, dict)
                or "image" not in item
                or "mask" not in item
                or not isinstance(item["image"], str)
                or not isinstance(item["mask"], str)
            ):
                raise ValueError(
                    f"Invalid dataset entry at index {idx}; "
                    "expected an object with string fields 'image' and 'mask'."
                )
            self.pairs.append({"image": item["image"], "mask": item["mask"]})

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        pair = self.pairs[index]
        image_path = Path(pair["image"])
        mask_path = Path(pair["mask"])

        img = Image.open(image_path).convert("RGB")
        mask_img = Image.open(mask_path).convert("L")

        if self.image_size is not None:
            img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
            mask_img = mask_img.resize((self.image_size, self.image_size), Image.NEAREST)

        image = np.asarray(img, dtype=np.float32) / 255.0

        mask_raw = np.asarray(mask_img, dtype=np.float32)
        mask = (mask_raw / 255.0)
        mask = (mask > 0.5).astype(np.float32)

        sample = {
            "image": image,
            "mask": mask,
        }
        if self.transform is not None:
            return self.transform(sample)
        return sample
