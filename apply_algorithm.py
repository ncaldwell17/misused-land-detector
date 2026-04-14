#!/usr/bin/env python3

import importlib
import json
import sys
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from utils import get_required_env, list_tile_images_for_ward

load_dotenv()


def load_detect_function(algorithm_name: str) -> Callable[[str], list[dict[str, Any]]]:
    module_name = f"algorithms.{algorithm_name}"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise ValueError(f"Algorithm module not found: {module_name}") from exc

    detect = getattr(module, "detect", None)
    if not callable(detect):
        raise ValueError(f'Module "{module_name}" does not expose callable detect(image_path: str).')
    return detect


def main() -> int:
    try:
        ward_number = get_required_env("WARD_NUMBER")
        algorithm_name = get_required_env("APPLY_ALGORITHM")
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    tile_candidates = list_tile_images_for_ward(ward_number)
    if not tile_candidates:
        print(
            (
                "Error: No tile PNG files found for this ward. "
                "Expected canonical location output/ward_<n>/tiles/."
            ),
            file=sys.stderr,
        )
        return 1

    first_tile = Path(tile_candidates[0]).resolve()
    image_path = str(first_tile)

    try:
        detect = load_detect_function(algorithm_name)
        detections = detect(image_path)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Using image: {image_path}", file=sys.stderr)
    print(f"Tile source directory: {first_tile.parent}", file=sys.stderr)
    print(json.dumps(detections, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
