import base64
import json
import mimetypes
import re
from pathlib import Path

from botocore.exceptions import ClientError, NoCredentialsError
from dotenv import load_dotenv

from algorithms import Detection
from utils import get_bedrock_runtime_client, get_bedrock_vision_model_id

load_dotenv()

ALLOWED_LABELS = {"surface_parking", "vacant_lot"}
MIN_POLYGON_AREA_PX2 = 1200.0
MAX_VACANT_ASPECT_RATIO = 6.0
AXIS_ALIGNMENT_TOLERANCE_PX = 3.0


def _normalize_response_to_json(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return stripped


def _extract_json_from_text(text: str) -> object | None:
    if not text:
        return None

    stripped = text.strip()
    candidates: list[str] = []

    if (stripped.startswith("[") and stripped.endswith("]")) or (
        stripped.startswith("{") and stripped.endswith("}")
    ):
        candidates.append(stripped)

    fenced_match = re.search(r"```(?:json)?\s*(\[.*\]|\{.*\})\s*```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fenced_match:
        candidates.append(fenced_match.group(1).strip())

    first_bracket = stripped.find("[")
    last_bracket = stripped.rfind("]")
    if first_bracket != -1 and last_bracket != -1 and last_bracket > first_bracket:
        candidates.append(stripped[first_bracket : last_bracket + 1].strip())

    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        candidates.append(stripped[first_brace : last_brace + 1].strip())

    for candidate in candidates:
        try:
            return json.loads(candidate)
        except Exception:
            continue
    return None


def _validate_detections(raw: object) -> list[Detection]:
    if not isinstance(raw, list):
        raise ValueError("Model response must be a JSON array.")

    detections: list[Detection] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"Detection at index {idx} is not an object.")

        label = item.get("label")
        if label not in ALLOWED_LABELS:
            raise ValueError(
                f"Invalid label at index {idx}: {label!r}. "
                f"Expected one of {sorted(ALLOWED_LABELS)}."
            )

        polygon = item.get("polygon")
        if not isinstance(polygon, list) or len(polygon) < 4:
            raise ValueError(f"Detection at index {idx} must include polygon with 4+ points.")

        normalized_polygon: list[list[float]] = []
        for p_idx, point in enumerate(polygon):
            if (
                not isinstance(point, (list, tuple))
                or len(point) != 2
                or not isinstance(point[0], (int, float))
                or not isinstance(point[1], (int, float))
            ):
                raise ValueError(
                    f"Invalid point at detection {idx}, point {p_idx}. "
                    "Each point must be [x, y] with numeric coordinates."
                )
            normalized_polygon.append([float(point[0]), float(point[1])])

        # Reject low-information placeholders and likely road strips.
        area = _polygon_area(normalized_polygon)
        if area < MIN_POLYGON_AREA_PX2:
            continue
        if label == "vacant_lot" and _polygon_aspect_ratio(normalized_polygon) > MAX_VACANT_ASPECT_RATIO:
            continue
        if _is_axis_aligned_rectangle(normalized_polygon):
            continue

        detections.append({"label": label, "polygon": normalized_polygon})

    return detections


def _polygon_area(points: list[list[float]]) -> float:
    if len(points) < 3:
        return 0.0
    area = 0.0
    for i, (x1, y1) in enumerate(points):
        x2, y2 = points[(i + 1) % len(points)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def _polygon_aspect_ratio(points: list[list[float]]) -> float:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    width = max(xs) - min(xs)
    height = max(ys) - min(ys)
    short = min(width, height)
    long = max(width, height)
    if short <= 0:
        return float("inf")
    return long / short


def _is_axis_aligned_rectangle(points: list[list[float]]) -> bool:
    if len(points) != 4:
        return False
    for i, (x1, y1) in enumerate(points):
        x2, y2 = points[(i + 1) % len(points)]
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        if dx > AXIS_ALIGNMENT_TOLERANCE_PX and dy > AXIS_ALIGNMENT_TOLERANCE_PX:
            return False
    return True


def detect(image_path: str) -> list[Detection]:
    model_id = get_bedrock_vision_model_id()
    client = get_bedrock_runtime_client()
    image_file = Path(image_path)
    image_bytes = image_file.read_bytes()
    image_b64 = base64.b64encode(image_bytes).decode("utf-8")
    media_type = mimetypes.guess_type(str(image_file))[0] or "image/png"

    prompt = """
Analyze this satellite image and return only high-confidence detections for:
1) surface_parking
2) vacant_lot

Visual definitions:
- surface_parking: contiguous asphalt/concrete parking area with visible parking behavior
  (painted stall lines and/or many parked cars in regular rows), open to sky, not covered by a roof.
- vacant_lot: undeveloped land parcel (bare soil, patchy grass, weeds) with no permanent building footprint.

Explicit exclusions (do NOT label these):
- residential backyards
- roads/streets/alleys/drive lanes
- driveways attached to homes
- rooftops or paved courtyards
- construction staging unless clearly an undeveloped lot parcel

Geometry rules:
- Trace the actual boundary, not a generic box.
- Follow edges closely; do not include neighboring roads or yards.
- Polygon points must be in image pixel coordinates [x, y], x rightward, y downward.
- Use at least 6 points when possible; avoid uniform same-size rectangles.
- If uncertain, skip the candidate.

Return JSON array only, with each element:
{"label":"surface_parking"|"vacant_lot","polygon":[[x,y], ...]}
No markdown. No prose.
""".strip()

    payload = {
        "anthropic_version": "bedrock-2023-05-31",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": image_b64,
                        },
                    },
                    {
                        "type": "text",
                        "text": (
                            "You are a strict JSON generator. Return only JSON, with no markdown and no extra text.\n\n"
                            + prompt
                        ),
                    },
                ],
            }
        ],
        "max_tokens": 4096,
        "temperature": 0,
        "tool_choice": {"type": "tool", "name": "json_output"},
        "tools": [
            {
                "name": "json_output",
                "description": "Output detection JSON for parking lots and vacant lots.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "detections": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "label": {"type": "string", "enum": ["surface_parking", "vacant_lot"]},
                                    "polygon": {
                                        "type": "array",
                                        "minItems": 4,
                                        "items": {
                                            "type": "array",
                                            "minItems": 2,
                                            "maxItems": 2,
                                            "items": {"type": "number"},
                                        },
                                    },
                                },
                                "required": ["label", "polygon"],
                            },
                        }
                    },
                    "required": ["detections"],
                },
            }
        ],
    }

    try:
        response = client.invoke_model(
            modelId=model_id,
            body=json.dumps(payload),
            contentType="application/json",
        )
    except NoCredentialsError as exc:
        raise RuntimeError(
            "AWS credentials not found for Bedrock. "
            "Set AWS_BEDROCK_ACCESS_KEY_ID and AWS_BEDROCK_SECRET_ACCESS_KEY."
        ) from exc
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "Unknown")
        msg = exc.response.get("Error", {}).get("Message", str(exc))
        raise RuntimeError(f"Bedrock API request failed: {code} - {msg}") from exc

    response_body = json.loads(response["body"].read())
    content_blocks = response_body.get("content", [])

    # Preferred path: tool output.
    for block in content_blocks:
        if block.get("type") == "tool_use":
            tool_input = block.get("input", {})
            if isinstance(tool_input, dict):
                detections = tool_input.get("detections")
                if detections is not None:
                    return _validate_detections(detections)

    # Fallback path: plain text JSON.
    text_blocks = [
        block.get("text", "")
        for block in content_blocks
        if block.get("type") == "text" and isinstance(block.get("text"), str)
    ]
    combined_text = "\n".join(text_blocks).strip()
    parsed = _extract_json_from_text(_normalize_response_to_json(combined_text))
    if isinstance(parsed, dict) and "detections" in parsed:
        parsed = parsed["detections"]
    if parsed is None:
        raise ValueError("No parseable detections found in Bedrock response.")
    return _validate_detections(parsed)
