#!/usr/bin/env python3

import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from tqdm import tqdm

# Ensure project root is on sys.path so `utils`, `algorithms`, etc. resolve.
_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from inference.convert_report_to_kml import convert_report_to_kml, derive_output_kml_path
from utils import (
    get_detection_report_path_for_ward,
    get_required_env,
    list_tile_images_for_ward,
)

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
        zoom = int(get_required_env("TILE_ZOOM"))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    tiles = list_tile_images_for_ward(ward_number)
    if not tiles:
        print(
            "Error: No tile PNG files found for this ward. "
            "Expected canonical location output/ward_<n>/tiles/.",
            file=sys.stderr,
        )
        return 1

    try:
        detect = load_detect_function(algorithm_name)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Ward {ward_number} | Algorithm: {algorithm_name} | Tiles: {len(tiles)}")

    results: list[dict[str, Any]] = []
    total_detections = 0
    failures = 0

    pbar = tqdm(tiles, desc="Detecting", unit="tile")
    for tile_path in pbar:
        tile_name = tile_path.name
        t0 = time.time()
        try:
            detections = detect(str(tile_path))
            latency = time.time() - t0
            total_detections += len(detections)

            results.append({
                "tile": tile_name,
                "latency_s": round(latency, 3),
                "detection_count": len(detections),
                "detections": detections,
            })

            pbar.set_postfix(
                detections=total_detections,
                failures=failures,
            )

        except Exception as exc:
            failures += 1
            pbar.set_postfix(detections=total_detections, failures=failures)
            tqdm.write(f"FAILED {tile_name}: {exc}", file=sys.stderr)

    pbar.close()

    # Build report
    successes = len(results)
    avg_latency = (
        sum(r["latency_s"] for r in results) / successes if successes else 0.0
    )

    report = {
        "summary": {
            "ward_number": ward_number,
            "algorithm": algorithm_name,
            "available_tiles": len(tiles),
            "processed_tiles": successes + failures,
            "successes": successes,
            "failures": failures,
            "total_detections": total_detections,
            "average_latency_s": round(avg_latency, 4),
        },
        "results": results,
    }

    # Save detection report JSON
    report_path = get_detection_report_path_for_ward(ward_number, algorithm_name)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))
    print(f"Report saved: {report_path}")

    # Convert to KML
    kml_path = derive_output_kml_path(ward_number, algorithm_name)
    try:
        placemarks, skipped = convert_report_to_kml(report_path, kml_path, zoom=zoom)
        print(f"KML saved:    {kml_path}")
        print(f"Placemarks:   {placemarks}")
        if skipped:
            print(f"Warning: skipped {skipped} result(s) with bad tile bounds", file=sys.stderr)
    except Exception as exc:
        print(f"Error converting to KML: {exc}", file=sys.stderr)

    # Summary
    print(f"\n--- Summary ---")
    print(f"Tiles processed: {successes}/{len(tiles)} ({failures} failures)")
    print(f"Total detections: {total_detections}")
    print(f"Avg latency: {avg_latency:.3f}s per tile")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
