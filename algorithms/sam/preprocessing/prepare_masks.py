#!/usr/bin/env python3

import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
from dotenv import load_dotenv
from PIL import Image
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, box
from shapely.geometry.base import BaseGeometry
from skimage.draw import polygon as draw_polygon

from utils import (
    enable_kml_drivers,
    get_required_env,
    get_tiles_dir_for_ward,
    get_ward_output_root,
    static_image_bounds_from_tile,
)

TILE_REGEX = re.compile(r"^tile_(\d+)_(\d+)\.png$")
TILE_SIZE = 640
ZOOM = 18
STATIC_MAP_SCALE = 1

load_dotenv()


def get_tile_directory(ward_number: str) -> Path:
    return get_tiles_dir_for_ward(ward_number)


def get_training_kml_path(ward_number: str) -> Path:
    training_dir = (get_ward_output_root(ward_number) / "training_data").resolve()
    kml_files = sorted(training_dir.glob("*.kml"))
    if len(kml_files) == 1:
        return kml_files[0].resolve()
    if len(kml_files) == 0:
        raise ValueError(
            f"Error: no .kml files found in {training_dir}. "
            "Place exactly one KML in output/ward_<n>/training_data/."
        )
    raise ValueError(
        f"Error: multiple .kml files found in {training_dir}. "
        "Keep exactly one KML in output/ward_<n>/training_data/."
    )


def lng_lat_to_pixel(
    lng: float,
    lat: float,
    min_lng: float,
    min_lat: float,
    max_lng: float,
    max_lat: float,
) -> tuple[float, float]:
    x_pixel = (lng - min_lng) / (max_lng - min_lng) * TILE_SIZE
    y_pixel = (max_lat - lat) / (max_lat - min_lat) * TILE_SIZE
    return x_pixel, y_pixel


def rasterize_polygon(
    poly: Polygon,
    mask: np.ndarray,
    min_lng: float,
    min_lat: float,
    max_lng: float,
    max_lat: float,
) -> None:
    def _xy(coord: tuple[float, ...]) -> tuple[float, float]:
        # KML-derived geometries may include Z: (lng, lat, z).
        if len(coord) < 2:
            raise ValueError(f"Invalid coordinate: {coord!r}")
        return float(coord[0]), float(coord[1])

    exterior = list(poly.exterior.coords)
    if len(exterior) < 3:
        return

    ext_x = []
    ext_y = []
    for coord in exterior:
        lng, lat = _xy(coord)
        x, y = lng_lat_to_pixel(lng, lat, min_lng, min_lat, max_lng, max_lat)
        ext_x.append(np.clip(x, 0, TILE_SIZE - 1))
        ext_y.append(np.clip(y, 0, TILE_SIZE - 1))

    rr, cc = draw_polygon(np.array(ext_y), np.array(ext_x), shape=mask.shape)
    mask[rr, cc] = 1

    # Remove holes so polygon interiors are respected.
    for interior in poly.interiors:
        ring = list(interior.coords)
        if len(ring) < 3:
            continue
        hole_x = []
        hole_y = []
        for coord in ring:
            lng, lat = _xy(coord)
            x, y = lng_lat_to_pixel(lng, lat, min_lng, min_lat, max_lng, max_lat)
            hole_x.append(np.clip(x, 0, TILE_SIZE - 1))
            hole_y.append(np.clip(y, 0, TILE_SIZE - 1))
        rr, cc = draw_polygon(np.array(hole_y), np.array(hole_x), shape=mask.shape)
        mask[rr, cc] = 0


def rasterize_geometry(
    geom: BaseGeometry,
    mask: np.ndarray,
    min_lng: float,
    min_lat: float,
    max_lng: float,
    max_lat: float,
) -> None:
    if geom.is_empty:
        return
    if isinstance(geom, Polygon):
        rasterize_polygon(geom, mask, min_lng, min_lat, max_lng, max_lat)
        return
    if isinstance(geom, MultiPolygon):
        for sub_geom in geom.geoms:
            rasterize_polygon(sub_geom, mask, min_lng, min_lat, max_lng, max_lat)
        return
    if isinstance(geom, GeometryCollection):
        for sub_geom in geom.geoms:
            rasterize_geometry(sub_geom, mask, min_lng, min_lat, max_lng, max_lat)


def main() -> int:
    try:
        ward_number = get_required_env("WARD_NUMBER")
        tile_dir = get_tile_directory(ward_number)
        kml_path = get_training_kml_path(ward_number)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if not tile_dir.exists():
        print(f"Error: tile directory does not exist: {tile_dir}", file=sys.stderr)
        return 1
    if not kml_path.exists():
        print(f"Error: KML file does not exist: {kml_path}", file=sys.stderr)
        return 1

    tile_paths = sorted(
        p for p in tile_dir.glob("tile_*.png") if TILE_REGEX.match(p.name)
    )
    if not tile_paths:
        print(f"Error: no tile_{{x}}_{{y}}.png files found in {tile_dir}", file=sys.stderr)
        return 1

    enable_kml_drivers()
    gdf = gpd.read_file(kml_path)
    if gdf.empty:
        print(f"Error: no features found in training KML: {kml_path}", file=sys.stderr)
        return 1

    if gdf.crs is not None and str(gdf.crs).upper() not in {"EPSG:4326", "WGS84"}:
        gdf = gdf.to_crs("EPSG:4326")

    geometries = [geom for geom in gdf.geometry if geom is not None and not geom.is_empty]
    if not geometries:
        print(f"Error: KML contains no valid geometries: {kml_path}", file=sys.stderr)
        return 1

    masks_dir = tile_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    generated_count = 0

    for tile_path in tile_paths:
        match = TILE_REGEX.match(tile_path.name)
        if match is None:
            continue

        tile_x = int(match.group(1))
        tile_y = int(match.group(2))
        bounds = static_image_bounds_from_tile(
            tile_x,
            tile_y,
            ZOOM,
            width_px=TILE_SIZE,
            height_px=TILE_SIZE,
            scale=STATIC_MAP_SCALE,
        )
        min_lng = bounds["min_lng"]
        min_lat = bounds["min_lat"]
        max_lng = bounds["max_lng"]
        max_lat = bounds["max_lat"]

        tile_bbox = box(min_lng, min_lat, max_lng, max_lat)
        intersecting = [geom for geom in geometries if geom.intersects(tile_bbox)]
        if not intersecting:
            continue

        mask = np.zeros((TILE_SIZE, TILE_SIZE), dtype=np.uint8)

        for geom in intersecting:
            clipped = geom.intersection(tile_bbox)
            rasterize_geometry(clipped, mask, min_lng, min_lat, max_lng, max_lat)

        if not mask.any():
            continue

        output_path = masks_dir / tile_path.name
        Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(output_path)
        generated_count += 1
        print(f"Saved mask: {output_path}")

    print(f"Total masks generated: {generated_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
