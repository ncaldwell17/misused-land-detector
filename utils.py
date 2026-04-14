#!/usr/bin/env python3

import math
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import boto3
import fiona
from botocore.config import Config
from fiona.drvsupport import supported_drivers
from shapely.geometry import box, shape
from shapely.geometry.base import BaseGeometry

WARD_PROPERTY_KEYS = {
    "name",
    "id",
    "ward",
    "ward_num",
    "ward_no",
    "wardnumber",
    "ward_number",
    "ward_numbe",
    "area_numbe",
}

KML_NS = {"kml": "http://www.opengis.net/kml/2.2"}


def get_required_env(name: str) -> str:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        raise ValueError(f"Error: {name} is not set in your environment or .env file.")
    return value.strip()


def validate_api_key(api_key: str) -> None:
    # Catch common .env formatting mistakes where another assignment gets
    # concatenated into the API key value.
    if "WARD_" in api_key or "=" in api_key:
        raise ValueError(
            "Error: MAPS_STATIC_API_KEY looks malformed. "
            "Check .env formatting and ensure each variable is on its own line."
        )


def get_output_dir_for_ward(ward_number: str) -> str:
    project_root = Path(__file__).resolve().parent
    override = os.getenv("WARD_OUTPUT_DIR")
    if override is not None and override.strip() != "":
        candidate = Path(override.strip())
        if candidate.is_absolute():
            return str(candidate)
        return str((project_root / candidate).resolve())
    return str((project_root / "output" / f"ward_{ward_number}").resolve())


def get_ward_output_root(ward_number: str) -> Path:
    return Path(get_output_dir_for_ward(ward_number)).resolve()


def get_tiles_dir_for_ward(ward_number: str) -> Path:
    return (get_ward_output_root(ward_number) / "tiles").resolve()


def get_json_dir_for_ward(ward_number: str) -> Path:
    return (get_ward_output_root(ward_number) / "json").resolve()


def get_kml_dir_for_ward(ward_number: str) -> Path:
    return (get_ward_output_root(ward_number) / "kml").resolve()


def get_detection_report_path_for_ward(ward_number: str, algorithm_name: str) -> Path:
    algo = (algorithm_name or "").strip() or "algorithm"
    return (get_json_dir_for_ward(ward_number) / f"detections_{algo}.json").resolve()


def list_tile_images_for_ward(ward_number: str) -> list[Path]:
    # Canonical layout is output/ward_<n>/tiles.
    # Backward compatibility: also read from output/ward_<n> if legacy tiles exist there.
    candidates = [get_tiles_dir_for_ward(ward_number), get_ward_output_root(ward_number)]
    seen_names: set[str] = set()
    found: list[Path] = []
    for directory in candidates:
        if not directory.exists():
            continue
        for tile_path in sorted(directory.glob("tile_*.png")):
            if tile_path.name in seen_names:
                continue
            seen_names.add(tile_path.name)
            found.append(tile_path.resolve())
    return found


def get_bedrock_region() -> str:
    return os.getenv("AWS_BEDROCK_REGION", "us-east-2").strip() or "us-east-2"


def get_bedrock_rate_limit() -> int:
    raw = os.getenv("AWS_BEDROCK_RATE_LIMIT", "150000").strip() or "150000"
    return int(raw)


def get_bedrock_vision_model_id() -> str:
    # Preferred variable name for image-capable Bedrock model/profile.
    preferred = os.getenv("AWS_BEDROCK_CLAUDE_VISION_MODEL_ID", "").strip()
    if preferred:
        return preferred

    # Backward compatibility with older naming.
    legacy = os.getenv("AWS_BEDROCK_CLAUDE_SONNET_4_INFERENCE_PROFILE", "").strip()
    if legacy:
        return legacy

    raise ValueError(
        "Error: AWS_BEDROCK_CLAUDE_VISION_MODEL_ID is not set in your environment or .env file."
    )


def get_bedrock_runtime_client():
    access_key = get_required_env("AWS_BEDROCK_ACCESS_KEY_ID")
    secret_key = get_required_env("AWS_BEDROCK_SECRET_ACCESS_KEY")
    region = get_bedrock_region()

    config = Config(
        read_timeout=120,
        connect_timeout=10,
        retries={"max_attempts": 2, "mode": "standard"},
    )
    return boto3.client(
        "bedrock-runtime",
        region_name=region,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=config,
    )


def enable_kml_drivers() -> None:
    # Fiona may ship with KML drivers disabled in supported_drivers
    # even when GDAL can read KML.
    supported_drivers["KML"] = "rw"
    supported_drivers["LIBKML"] = "rw"


def matches_ward(feature: dict, ward_number: str) -> bool:
    ward_text = str(ward_number).strip()

    # Fiona often stores feature attributes under "properties". Prefer explicit
    # ward-like attributes over Fiona's feature-level index id.
    props = feature.get("properties") or {}
    for raw_key, value in props.items():
        key = str(raw_key).lower() if raw_key is not None else ""
        value_text = str(value).strip() if value is not None else ""
        if not value_text:
            continue
        if key in WARD_PROPERTY_KEYS and value_text == ward_text:
            return True

    return False


def _geometry_from_feature(feature: dict) -> BaseGeometry:
    geometry_mapping = feature.get("geometry")
    if geometry_mapping is None:
        raise ValueError("Matched feature has no geometry.")
    return shape(geometry_mapping)


def _parse_int_like(value: str) -> int | None:
    text = str(value).strip()
    if not text:
        return None
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    match = re.search(r"-?\d+", text)
    if match:
        return int(match.group(0))
    return None


def _ward_number_from_placemark(placemark: ET.Element) -> int | None:
    # KML ExtendedData style 1: <Data name="ward"><value>43</value></Data>
    for data_el in placemark.findall("./kml:ExtendedData/kml:Data", KML_NS):
        name = (data_el.attrib.get("name") or "").strip().lower()
        if name in {"ward", "ward_id", "wardid"}:
            value_el = data_el.find("./kml:value", KML_NS)
            if value_el is not None and value_el.text is not None:
                parsed = _parse_int_like(value_el.text)
                if parsed is not None:
                    return parsed

    # KML ExtendedData style 2: <SchemaData><SimpleData name="ward">43</SimpleData>
    for simple_data_el in placemark.findall(".//kml:SimpleData", KML_NS):
        name = (simple_data_el.attrib.get("name") or "").strip().lower()
        if name in {"ward", "ward_id", "wardid"} and simple_data_el.text is not None:
            parsed = _parse_int_like(simple_data_el.text)
            if parsed is not None:
                return parsed

    return None


def _matching_placemark_indices_from_kml(kml_path: str, ward_number: str) -> list[int]:
    ward_int = _parse_int_like(ward_number)
    if ward_int is None:
        return []
    root = ET.parse(kml_path).getroot()
    matches: list[int] = []
    for idx, placemark in enumerate(root.findall(".//kml:Placemark", KML_NS)):
        pm_ward = _ward_number_from_placemark(placemark)
        if pm_ward == ward_int:
            matches.append(idx)
    return matches


def load_ward_geometry(kml_path: str, ward_number: str) -> BaseGeometry:
    xml_index_matches: list[int] = []
    try:
        xml_index_matches = _matching_placemark_indices_from_kml(kml_path, ward_number)
    except Exception:
        # Non-fatal: we'll continue with Fiona-based fallbacks.
        xml_index_matches = []

    try:
        enable_kml_drivers()
        with fiona.open(kml_path) as src:
            features = list(src)
    except Exception as exc:
        raise RuntimeError(f"Error opening KML file: {exc}") from exc

    # 0) Preferred path: match integer ward from raw KML ExtendedData.
    if len(xml_index_matches) == 1:
        match_idx = xml_index_matches[0]
        if 0 <= match_idx < len(features):
            return _geometry_from_feature(features[match_idx])
    if len(xml_index_matches) > 1:
        raise ValueError(
            f"Multiple placemarks matched ward '{ward_number}' in KML ExtendedData: {xml_index_matches}"
        )

    ward_text = str(ward_number).strip()

    # 1) Explicit property match (preferred and unambiguous).
    property_matches = [feature for feature in features if matches_ward(feature, ward_text)]
    if len(property_matches) == 1:
        return _geometry_from_feature(property_matches[0])
    if len(property_matches) > 1:
        raise ValueError(f"Multiple features matched ward '{ward_text}' via attributes.")

    # 2) Numeric fallback for datasets whose properties are blank and where
    #    Fiona assigns zero-based feature ids in sequence (common in some KMLs).
    try:
        ward_int = int(ward_text)
    except ValueError:
        ward_int = None

    if ward_int is not None:
        id_to_feature: dict[int, dict] = {}
        numeric_ids: list[int] = []
        for feature in features:
            feature_id = feature.get("id")
            if feature_id is None:
                continue
            try:
                numeric_id = int(str(feature_id).strip())
            except ValueError:
                continue
            numeric_ids.append(numeric_id)
            id_to_feature[numeric_id] = feature

        contiguous_zero_based = (
            bool(numeric_ids)
            and min(numeric_ids) == 0
            and max(numeric_ids) == len(features) - 1
            and len(set(numeric_ids)) == len(features)
        )
        if contiguous_zero_based:
            zero_based_id = ward_int - 1
            if zero_based_id in id_to_feature:
                return _geometry_from_feature(id_to_feature[zero_based_id])

        # Legacy fallback: exact feature id match.
        if ward_int in id_to_feature:
            return _geometry_from_feature(id_to_feature[ward_int])

    raise ValueError(f"No feature found with name or id matching ward '{ward_number}'.")


def deg_to_tile(lat: float, lng: float, zoom: int) -> tuple[int, int]:
    n = 2**zoom
    x = math.floor((lng + 180.0) / 360.0 * n)
    y = math.floor(
        (1.0 - math.log(math.tan(math.radians(lat)) + 1.0 / math.cos(math.radians(lat))) / math.pi)
        / 2.0
        * n
    )
    return x, y


def get_tiles(bounds: tuple[float, float, float, float], zoom: int) -> list[tuple[int, int]]:
    minx, miny, maxx, maxy = bounds

    # Northwest corner
    min_x, min_y = deg_to_tile(maxy, minx, zoom)
    # Southeast corner
    max_x, max_y = deg_to_tile(miny, maxx, zoom)

    tiles = []
    for x in range(min_x, max_x + 1):
        for y in range(min_y, max_y + 1):
            tiles.append((x, y))
    return tiles


def tile_to_bounds(x: int, y: int, zoom: int) -> dict[str, float]:
    n = 2**zoom

    def tile_xy_to_lat_lng(tile_x: int, tile_y: int) -> tuple[float, float]:
        lng = tile_x / n * 360.0 - 180.0
        lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * tile_y / n))))
        return lat, lng

    nw_lat, nw_lng = tile_xy_to_lat_lng(x, y)
    ne_lat, ne_lng = tile_xy_to_lat_lng(x + 1, y)
    sw_lat, sw_lng = tile_xy_to_lat_lng(x, y + 1)
    se_lat, se_lng = tile_xy_to_lat_lng(x + 1, y + 1)

    corner_lats = [nw_lat, ne_lat, sw_lat, se_lat]
    corner_lngs = [nw_lng, ne_lng, sw_lng, se_lng]
    min_lat = min(corner_lats)
    max_lat = max(corner_lats)
    min_lng = min(corner_lngs)
    max_lng = max(corner_lngs)

    return {
        "min_lat": min_lat,
        "min_lng": min_lng,
        "max_lat": max_lat,
        "max_lng": max_lng,
        "center_lat": (min_lat + max_lat) / 2.0,
        "center_lng": (min_lng + max_lng) / 2.0,
    }


def static_image_bounds_from_center(
    center_lat: float,
    center_lng: float,
    zoom: int,
    width_px: int,
    height_px: int,
    scale: int = 1,
) -> dict[str, float]:
    # Google Static Maps covers width_px*scale by height_px*scale world pixels at the
    # requested zoom, centered on center_lat/center_lng.
    world_size = 256.0 * (2**zoom)
    pixel_width = float(width_px * scale)
    pixel_height = float(height_px * scale)

    center_x = (center_lng + 180.0) / 360.0 * world_size
    center_y = (
        1.0
        - math.log(math.tan(math.radians(center_lat)) + 1.0 / math.cos(math.radians(center_lat))) / math.pi
    ) / 2.0 * world_size

    min_x = center_x - pixel_width / 2.0
    max_x = center_x + pixel_width / 2.0
    min_y = center_y - pixel_height / 2.0
    max_y = center_y + pixel_height / 2.0

    def pixel_to_lat_lng(pixel_x: float, pixel_y: float) -> tuple[float, float]:
        lng = pixel_x / world_size * 360.0 - 180.0
        lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * pixel_y / world_size))))
        return lat, lng

    max_lat, min_lng = pixel_to_lat_lng(min_x, min_y)
    min_lat, max_lng = pixel_to_lat_lng(max_x, max_y)
    return {
        "min_lat": min_lat,
        "min_lng": min_lng,
        "max_lat": max_lat,
        "max_lng": max_lng,
        "center_lat": center_lat,
        "center_lng": center_lng,
    }


def static_image_bounds_from_tile(
    x: int,
    y: int,
    zoom: int,
    width_px: int,
    height_px: int,
    scale: int = 1,
) -> dict[str, float]:
    tile_bounds = tile_to_bounds(x, y, zoom)
    return static_image_bounds_from_center(
        center_lat=tile_bounds["center_lat"],
        center_lng=tile_bounds["center_lng"],
        zoom=zoom,
        width_px=width_px,
        height_px=height_px,
        scale=scale,
    )


def get_intersecting_tiles(ward_geom: BaseGeometry, zoom: int) -> list[tuple[int, int]]:
    filtered_tiles = []
    tiles = get_tiles(ward_geom.bounds, zoom)
    for tile_x, tile_y in tiles:
        tile_bounds = tile_to_bounds(tile_x, tile_y, zoom)
        tile_geom = box(
            tile_bounds["min_lng"],
            tile_bounds["min_lat"],
            tile_bounds["max_lng"],
            tile_bounds["max_lat"],
        )
        if tile_geom.intersects(ward_geom):
            filtered_tiles.append((tile_x, tile_y))
    return filtered_tiles
