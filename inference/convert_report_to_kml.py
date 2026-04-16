#!/usr/bin/env python3

import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

from dotenv import load_dotenv
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
from shapely.ops import transform, unary_union

# Ensure project root is on sys.path so `utils` resolves.
_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from utils import (
    get_detection_report_path_for_ward,
    get_json_dir_for_ward,
    get_kml_dir_for_ward,
    get_output_dir_for_ward,
    get_required_env,
    tile_to_bounds,
)

load_dotenv()


PIXEL_SIZE = 640.0


def load_report_results(report_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(report_path.read_text())
    if isinstance(raw, dict) and isinstance(raw.get("results"), list):
        return [r for r in raw["results"] if isinstance(r, dict)]
    if isinstance(raw, list):
        return [r for r in raw if isinstance(r, dict)]
    raise ValueError(
        f"Unsupported report structure in {report_path}. Expected a list or an object with 'results'."
    )


def reproject_pixel_to_lat_lng(
    x: float,
    y: float,
    min_lng: float,
    min_lat: float,
    max_lng: float,
    max_lat: float,
) -> tuple[float, float]:
    lng = min_lng + (x / PIXEL_SIZE) * (max_lng - min_lng)
    lat = max_lat - (y / PIXEL_SIZE) * (max_lat - min_lat)
    return lat, lng


def parse_tile_xy(tile_name: str) -> tuple[int, int]:
    match = re.match(r"^tile_(\d+)_(\d+)(?:\.png)?$", tile_name.strip())
    if not match:
        raise ValueError(
            f"Could not parse tile coordinates from {tile_name!r}. "
            "Expected format tile_<x>_<y>.png"
        )
    return int(match.group(1)), int(match.group(2))


def tile_bounds_from_result(result: dict[str, Any], zoom: int) -> dict[str, float]:
    # Preferred: use explicit bounds if report includes them.
    explicit = result.get("tile_bounds")
    if isinstance(explicit, dict):
        needed = ("min_lat", "min_lng", "max_lat", "max_lng")
        if all(k in explicit for k in needed):
            return {
                "min_lat": float(explicit["min_lat"]),
                "min_lng": float(explicit["min_lng"]),
                "max_lat": float(explicit["max_lat"]),
                "max_lng": float(explicit["max_lng"]),
            }

    tile_name = result.get("tile")
    if not isinstance(tile_name, str):
        raise ValueError("Missing string tile name in report result.")
    tile_x, tile_y = parse_tile_xy(tile_name)
    return tile_to_bounds(tile_x, tile_y, zoom)


def _get_merge_distance_meters() -> float:
    raw = os.getenv("KML_MERGE_DISTANCE_METERS", "6.0").strip() or "6.0"
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid KML_MERGE_DISTANCE_METERS value {raw!r}; expected a non-negative float."
        ) from exc
    if value < 0:
        raise ValueError("KML_MERGE_DISTANCE_METERS must be non-negative.")
    return value


def kml_color_for_label(label: str) -> str:
    # KML color format is aabbggrr.
    if label == "misused_land":
        return "ff0000ff"  # red
    if label == "surface_parking":
        return "ff0000ff"  # red
    if label == "vacant_lot":
        return "ff00ffff"  # yellow
    return "ffffffff"  # white fallback


def _extract_polygons(geom: Polygon | MultiPolygon | GeometryCollection) -> list[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return [poly for poly in geom.geoms if not poly.is_empty]
    if isinstance(geom, GeometryCollection):
        polygons: list[Polygon] = []
        for sub in geom.geoms:
            if isinstance(sub, (Polygon, MultiPolygon, GeometryCollection)):
                polygons.extend(_extract_polygons(sub))
        return polygons
    return []


def _merge_polygons_by_label(
    polygons_by_label: dict[str, list[Polygon]],
    merge_distance_meters: float,
) -> dict[str, list[Polygon]]:
    merged: dict[str, list[Polygon]] = {}
    meters_per_degree_lat = 111_320.0

    for label, polygons in polygons_by_label.items():
        if not polygons:
            merged[label] = []
            continue

        mean_lat = sum(poly.centroid.y for poly in polygons) / len(polygons)
        meters_per_degree_lon = max(
            1e-6, meters_per_degree_lat * math.cos(math.radians(mean_lat))
        )

        def _to_local(x: float, y: float, z: float | None = None):
            return (x * meters_per_degree_lon, y * meters_per_degree_lat)

        def _to_geo(x: float, y: float, z: float | None = None):
            return (x / meters_per_degree_lon, y / meters_per_degree_lat)

        local_polygons = [transform(_to_local, poly) for poly in polygons]

        if merge_distance_meters > 0:
            expanded = [poly.buffer(merge_distance_meters) for poly in local_polygons]
            merged_local = unary_union(expanded).buffer(-merge_distance_meters)
        else:
            merged_local = unary_union(local_polygons)

        merged_polygons: list[Polygon] = []
        for poly_local in _extract_polygons(merged_local):
            poly_geo = transform(_to_geo, poly_local)
            if not poly_geo.is_valid:
                poly_geo = poly_geo.buffer(0)
            if poly_geo.is_empty:
                continue
            merged_polygons.extend(_extract_polygons(poly_geo))

        merged[label] = merged_polygons

    return merged


def convert_report_to_kml(report_path: Path, output_kml_path: Path, zoom: int) -> tuple[int, int]:
    results = load_report_results(report_path)
    merge_distance_meters = _get_merge_distance_meters()

    ns = "http://www.opengis.net/kml/2.2"
    ET.register_namespace("", ns)
    kml = ET.Element(f"{{{ns}}}kml")
    doc = ET.SubElement(kml, f"{{{ns}}}Document")

    # Shared styles
    for style_id, label in (("misused_land_style", "misused_land"), ("surface_parking_style", "surface_parking"), ("vacant_lot_style", "vacant_lot")):
        style = ET.SubElement(doc, f"{{{ns}}}Style", id=style_id)
        line_style = ET.SubElement(style, f"{{{ns}}}LineStyle")
        ET.SubElement(line_style, f"{{{ns}}}color").text = kml_color_for_label(label)
        ET.SubElement(line_style, f"{{{ns}}}width").text = "2"
        poly_style = ET.SubElement(style, f"{{{ns}}}PolyStyle")
        ET.SubElement(poly_style, f"{{{ns}}}color").text = kml_color_for_label(label)
        ET.SubElement(poly_style, f"{{{ns}}}fill").text = "1"
        ET.SubElement(poly_style, f"{{{ns}}}outline").text = "1"

    placemark_count = 0
    skipped_bounds_count = 0
    polygons_by_label: dict[str, list[Polygon]] = {
        "misused_land": [],
        "surface_parking": [],
        "vacant_lot": [],
    }

    for result in results:
        detections = result.get("detections")
        if not isinstance(detections, list):
            continue

        try:
            bounds = tile_bounds_from_result(result, zoom=zoom)
        except Exception:
            skipped_bounds_count += 1
            continue

        min_lat = bounds["min_lat"]
        min_lng = bounds["min_lng"]
        max_lat = bounds["max_lat"]
        max_lng = bounds["max_lng"]

        for det in detections:
            if not isinstance(det, dict):
                continue
            label = det.get("label")
            polygon = det.get("polygon")
            if label not in {"misused_land", "surface_parking", "vacant_lot"} or not isinstance(polygon, list):
                continue

            lng_lat_coords: list[tuple[float, float]] = []
            valid_polygon = True
            for point in polygon:
                if (
                    not isinstance(point, (list, tuple))
                    or len(point) != 2
                    or not isinstance(point[0], (int, float))
                    or not isinstance(point[1], (int, float))
                ):
                    valid_polygon = False
                    break
                lat, lng = reproject_pixel_to_lat_lng(
                    float(point[0]),
                    float(point[1]),
                    min_lng=min_lng,
                    min_lat=min_lat,
                    max_lng=max_lng,
                    max_lat=max_lat,
                )
                lng_lat_coords.append((lng, lat))
            if not valid_polygon or len(lng_lat_coords) < 3:
                continue

            if lng_lat_coords[0] != lng_lat_coords[-1]:
                lng_lat_coords.append(lng_lat_coords[0])

            try:
                poly = Polygon(lng_lat_coords)
            except Exception:
                continue
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty:
                continue

            polygons_by_label[label].append(poly)

    merged_by_label = _merge_polygons_by_label(
        polygons_by_label,
        merge_distance_meters=merge_distance_meters,
    )

    for label, polygons in merged_by_label.items():
        for poly in polygons:
            exterior = list(poly.exterior.coords)
            if len(exterior) < 4:
                continue

            placemark = ET.SubElement(doc, f"{{{ns}}}Placemark")
            ET.SubElement(placemark, f"{{{ns}}}name").text = label
            style_id = f"{label}_style"
            ET.SubElement(placemark, f"{{{ns}}}styleUrl").text = f"#{style_id}"

            polygon_el = ET.SubElement(placemark, f"{{{ns}}}Polygon")
            ET.SubElement(polygon_el, f"{{{ns}}}tessellate").text = "1"
            outer = ET.SubElement(polygon_el, f"{{{ns}}}outerBoundaryIs")
            ring = ET.SubElement(outer, f"{{{ns}}}LinearRing")
            coordinates = ET.SubElement(ring, f"{{{ns}}}coordinates")
            coordinates.text = " ".join(
                f"{lng:.8f},{lat:.8f},0" for lng, lat in exterior
            )
            placemark_count += 1

    output_kml_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(kml).write(output_kml_path, encoding="utf-8", xml_declaration=True)
    return placemark_count, skipped_bounds_count


def derive_report_path(project_root: Path, ward_number: str, algorithm_name: str) -> Path:
    output_dir = Path(get_output_dir_for_ward(ward_number))
    json_dir = get_json_dir_for_ward(ward_number)
    canonical = get_detection_report_path_for_ward(ward_number, algorithm_name)
    candidates = [
        canonical,
        json_dir / "practice_apply_algorithm_report.json",
        output_dir / f"practice_{algorithm_name}_report.json",
        output_dir / "practice_apply_algorithm_report.json",
        project_root / "output" / "practice_apply_algorithm_report.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    # If none exist, return the most likely candidate and let caller print a clear error.
    return canonical.resolve()


def derive_output_kml_path(ward_number: str, algorithm_name: str) -> Path:
    return (get_kml_dir_for_ward(ward_number) / f"detections_{algorithm_name}.kml").resolve()


def main() -> int:
    project_root = Path(__file__).resolve().parent

    try:
        ward_number = get_required_env("WARD_NUMBER")
        algorithm_name = os.getenv("APPLY_ALGORITHM", "").strip() or "algorithm"
        zoom = int(os.getenv("TILE_ZOOM", "18"))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: TILE_ZOOM must be an integer ({exc})", file=sys.stderr)
        return 1

    report_path = derive_report_path(project_root, ward_number, algorithm_name)
    output_kml_path = derive_output_kml_path(ward_number, algorithm_name)

    if not report_path.exists():
        print(f"Error: report file not found: {report_path}", file=sys.stderr)
        print(
            "Hint: run tests/practice_apply_algorithm.py first to generate a practice report.",
            file=sys.stderr,
        )
        return 1

    try:
        placemarks, skipped_bounds = convert_report_to_kml(report_path, output_kml_path, zoom=zoom)
    except Exception as exc:
        print(f"Error converting report to KML: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote KML: {output_kml_path}")
    print(f"Source report: {report_path}")
    print(f"Placemarks: {placemarks}")
    if skipped_bounds:
        print(
            f"Warning: skipped {skipped_bounds} result(s) due to missing/invalid tile bounds data",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
