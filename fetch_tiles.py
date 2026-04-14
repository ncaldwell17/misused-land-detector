#!/usr/bin/env python3

import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from dotenv import load_dotenv
from tqdm import tqdm


from utils import (
    get_intersecting_tiles,
    get_required_env,
    get_tiles_dir_for_ward,
    load_ward_geometry,
    tile_to_bounds,
    validate_api_key,
)

load_dotenv()


def fetch_tile(
    x: int,
    y: int,
    center_lat: float,
    center_lng: float,
    api_key: str,
    zoom: int,
    output_dir: str,
) -> Path:
    base_url = "https://maps.googleapis.com/maps/api/staticmap"
    params = {
        "center": f"{center_lat},{center_lng}",
        "zoom": zoom,
        "size": "640x640",
        "maptype": "satellite",
        "key": api_key,
    }

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    tile_path = output_path / f"tile_{x}_{y}.png"
    if tile_path.exists():
        return tile_path

    # Backward compatibility for older layout where tiles were written directly
    # under output/ward_<n>/ without the /tiles subfolder.
    if output_path.name == "tiles":
        legacy_tile_path = output_path.parent / f"tile_{x}_{y}.png"
        if legacy_tile_path.exists():
            tile_path.write_bytes(legacy_tile_path.read_bytes())
            return tile_path

    response = requests.get(base_url, params=params, timeout=30)
    response.raise_for_status()
    tile_path.write_bytes(response.content)
    return tile_path


def main() -> int:
    try:
        api_key = get_required_env("MAPS_STATIC_API_KEY")
        validate_api_key(api_key)
        kml_path = get_required_env("WARD_KML_PATH")
        ward_number = get_required_env("WARD_NUMBER")
        output_dir = get_tiles_dir_for_ward(ward_number)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    zoom = int(os.getenv("TILE_ZOOM", "18"))

    try:
        ward_geom = load_ward_geometry(kml_path, ward_number)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1

    minx, miny, maxx, maxy = ward_geom.bounds
    filtered_tiles = get_intersecting_tiles(ward_geom, zoom)
    total = len(filtered_tiles)

    print(f"Bounding box: ({minx}, {miny}, {maxx}, {maxy})")
    print(f"Ward: {ward_number}")
    print(f"Zoom: {zoom}")
    print(f"Tiles dir: {output_dir}")
    print(f"Tiles remaining after filtering: {total}")
    if total == 0:
        print("No intersecting tiles to fetch.")
        return 0

    with ThreadPoolExecutor(max_workers=10) as executor:
        future_to_tile = {}
        for tile_x, tile_y in filtered_tiles:
            tile_bounds = tile_to_bounds(tile_x, tile_y, zoom)
            future = executor.submit(
                fetch_tile,
                tile_x,
                tile_y,
                tile_bounds["center_lat"],
                tile_bounds["center_lng"],
                api_key,
                zoom,
                str(output_dir),
            )
            future_to_tile[future] = (tile_x, tile_y)

        completed = 0
        failed = 0
        progress = None
        if tqdm is not None:
            progress = tqdm(total=total, desc="Fetching tiles", unit="tile", dynamic_ncols=True)
        else:
            print("Fetching tiles... (install tqdm for an animated progress bar)")

        for future in as_completed(future_to_tile):
            tile_x, tile_y = future_to_tile[future]
            completed += 1
            try:
                future.result()
            except Exception as exc:
                failed += 1
                error_msg = f"Error fetching tile_{tile_x}_{tile_y}.png ({completed} of {total}): {exc}"
                if progress is not None:
                    tqdm.write(error_msg)
                else:
                    print(error_msg, file=sys.stderr)
            if progress is not None:
                progress.update(1)
                progress.set_postfix_str(f"last=tile_{tile_x}_{tile_y}")
            else:
                print(
                    f"\rProgress: {completed}/{total} | failed={failed} | "
                    f"last=tile_{tile_x}_{tile_y}",
                    end="",
                    flush=True,
                )

        if progress is not None:
            progress.close()
        else:
            print()

    print(f"Done. Success: {total - failed} | Failed: {failed}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
