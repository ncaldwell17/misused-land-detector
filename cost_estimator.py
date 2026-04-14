#!/usr/bin/env python3

import os
import sys

from dotenv import load_dotenv

from utils import get_intersecting_tiles, get_required_env, load_ward_geometry

load_dotenv()


def main() -> int:
    try:
        kml_path = get_required_env("WARD_KML_PATH")
        ward_number = get_required_env("WARD_NUMBER")
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    zoom = int(os.getenv("TILE_ZOOM", "18"))
    cost_per_tile = float(os.getenv("COST_PER_TILE", "0.002"))

    try:
        ward_geom = load_ward_geometry(kml_path, ward_number)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1

    tiles = get_intersecting_tiles(ward_geom, zoom)
    minx, miny, maxx, maxy = ward_geom.bounds
    tile_count = len(tiles)
    estimated_cost = tile_count * cost_per_tile

    print(f"Bounding box: ({minx}, {miny}, {maxx}, {maxy})")
    print(f"Ward: {ward_number}")
    print(f"Zoom: {zoom}")
    print(f"Number of tiles: {tile_count}")
    print(f"Estimated cost: ${estimated_cost:,.2f}")
    print("Safe mode: no images were fetched.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
