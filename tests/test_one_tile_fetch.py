#!/usr/bin/env python3

import os
import sys
import time

from dotenv import load_dotenv

from fetch_tiles import fetch_tile
from utils import (
    get_intersecting_tiles,
    get_required_env,
    get_tiles_dir_for_ward,
    load_ward_geometry,
    tile_to_bounds,
    validate_api_key,
)

load_dotenv()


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
    tiles = get_intersecting_tiles(ward_geom, zoom)

    print(f"Ward: {ward_number}")
    print(f"Zoom: {zoom}")
    print(f"Bounding box: ({minx}, {miny}, {maxx}, {maxy})")
    print(f"Filtered tile count: {len(tiles)}")

    if not tiles:
        print("No intersecting tiles to test.")
        return 1

    tile_x, tile_y = tiles[0]
    bounds = tile_to_bounds(tile_x, tile_y, zoom)
    tile_path = output_dir / f"tile_{tile_x}_{tile_y}.png"
    existed_before = tile_path.exists()

    print(f"Testing tile: ({tile_x}, {tile_y})")
    print(f"Tile center: ({bounds['center_lat']}, {bounds['center_lng']})")
    print(
        "Tile bounds: "
        f"min_lat={bounds['min_lat']}, min_lng={bounds['min_lng']}, "
        f"max_lat={bounds['max_lat']}, max_lng={bounds['max_lng']}"
    )
    print(f"Output path: {tile_path}")
    print(f"File existed before fetch: {existed_before}")

    started = time.perf_counter()
    saved_path = fetch_tile(
        tile_x,
        tile_y,
        bounds["center_lat"],
        bounds["center_lng"],
        api_key,
        zoom,
        str(output_dir),
    )
    elapsed_s = time.perf_counter() - started

    file_size = saved_path.stat().st_size
    with saved_path.open("rb") as image_file:
        header = image_file.read(8)
    is_png = header == b"\x89PNG\r\n\x1a\n"

    print(f"Fetched file: {saved_path.name}")
    print(f"Elapsed seconds: {elapsed_s:.3f}")
    print(f"Saved file size (bytes): {file_size}")
    print(f"PNG signature valid: {is_png}")
    print(f"File exists after fetch: {saved_path.exists()}")
    if existed_before:
        print("Note: file already existed, so this run may have skipped network fetch.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
