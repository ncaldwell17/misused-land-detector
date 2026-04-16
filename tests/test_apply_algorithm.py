#!/usr/bin/env python3

import json
import os
import sys
import time

from dotenv import load_dotenv

from inference.apply_algorithm import load_detect_function
from utils import (
    get_detection_report_path_for_ward,
    get_required_env,
    get_tiles_dir_for_ward,
    list_tile_images_for_ward,
)

load_dotenv()


def _safe_int_env(name: str, default: int) -> int:
    raw = os.getenv(name, str(default)).strip() or str(default)
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Error: {name} must be an integer, got {raw!r}.") from exc


def main() -> int:
    try:
        ward_number = get_required_env("WARD_NUMBER")
        algorithm_name = get_required_env("APPLY_ALGORITHM")
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    max_tiles = _safe_int_env("PRACTICE_MAX_TILES", 10)
    start_index = _safe_int_env("PRACTICE_START_INDEX", 0)
    if max_tiles <= 0:
        print("Error: PRACTICE_MAX_TILES must be > 0.", file=sys.stderr)
        return 1
    if start_index < 0:
        print("Error: PRACTICE_START_INDEX must be >= 0.", file=sys.stderr)
        return 1

    # Canonical, ward-grouped report location. Intentionally overwritten each run.
    report_file = get_detection_report_path_for_ward(ward_number, algorithm_name)
    tile_candidates = list_tile_images_for_ward(ward_number)
    if not tile_candidates:
        print(
            "Error: No tile PNG files found for this ward. "
            "Expected canonical location output/ward_<n>/tiles/.",
            file=sys.stderr,
        )
        return 1

    selected_tiles = tile_candidates[start_index : start_index + max_tiles]
    if not selected_tiles:
        print(
            f"Error: PRACTICE_START_INDEX={start_index} is beyond available tiles ({len(tile_candidates)}).",
            file=sys.stderr,
        )
        return 1

    try:
        detect = load_detect_function(algorithm_name)
    except Exception as exc:
        print(f"Error loading algorithm {algorithm_name!r}: {exc}", file=sys.stderr)
        return 1

    print("Practice Apply Algorithm")
    print("------------------------")
    print(f"Ward: {ward_number}")
    print(f"Algorithm: {algorithm_name}")
    print(f"Canonical tiles directory: {get_tiles_dir_for_ward(ward_number)}")
    print(f"Total available tiles: {len(tile_candidates)}")
    print(f"Running tiles: {len(selected_tiles)} (start index {start_index})")

    results = []
    total_surface = 0
    total_vacant = 0
    total_detections = 0
    total_latency = 0.0
    failures = 0

    for i, tile_path in enumerate(selected_tiles, start=1):
        started = time.perf_counter()
        try:
            detections = detect(str(tile_path))
            latency_s = time.perf_counter() - started
            total_latency += latency_s

            surface_count = sum(1 for d in detections if d.get("label") == "surface_parking")
            vacant_count = sum(1 for d in detections if d.get("label") == "vacant_lot")
            detection_count = len(detections)

            total_surface += surface_count
            total_vacant += vacant_count
            total_detections += detection_count

            print(
                f"{i}/{len(selected_tiles)} {tile_path.name} | "
                f"detections={detection_count} surface={surface_count} vacant={vacant_count} "
                f"latency={latency_s:.2f}s"
            )

            results.append(
                {
                    "tile": tile_path.name,
                    "latency_s": round(latency_s, 4),
                    "detection_count": detection_count,
                    "surface_parking_count": surface_count,
                    "vacant_lot_count": vacant_count,
                    "detections": detections,
                }
            )
        except Exception as exc:
            failures += 1
            latency_s = time.perf_counter() - started
            print(f"{i}/{len(selected_tiles)} {tile_path.name} | ERROR: {exc}", file=sys.stderr)
            results.append(
                {
                    "tile": tile_path.name,
                    "latency_s": round(latency_s, 4),
                    "error": str(exc),
                }
            )

    success_count = len(selected_tiles) - failures
    avg_latency = (total_latency / success_count) if success_count else 0.0

    summary = {
        "ward_number": ward_number,
        "algorithm": algorithm_name,
        "tile_directory": str(selected_tiles[0].parent),
        "available_tiles": len(tile_candidates),
        "processed_tiles": len(selected_tiles),
        "successes": success_count,
        "failures": failures,
        "total_detections": total_detections,
        "surface_parking_total": total_surface,
        "vacant_lot_total": total_vacant,
        "average_latency_s": round(avg_latency, 4),
    }

    print("------------------------")
    print(
        "Summary | "
        f"success={summary['successes']} failure={summary['failures']} "
        f"detections={summary['total_detections']} "
        f"surface={summary['surface_parking_total']} vacant={summary['vacant_lot_total']} "
        f"avg_latency={summary['average_latency_s']:.2f}s"
    )

    report = {
        "summary": summary,
        "results": results,
    }
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, indent=2))
    print(f"Saved report: {report_file}")

    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
