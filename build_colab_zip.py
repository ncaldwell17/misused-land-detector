#!/usr/bin/env python3
"""Build a Colab-friendly zip bundle.

Includes:
- training_data/train.json + val.json (paths rewritten to /content/...)
- optional training_data/probe_set.json (paths rewritten to /content/...)
- all image/mask files referenced by train/val (+ probe_set if present)
- Python source files under algorithms/ and inference/, plus utils.py
"""

import argparse
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = (PROJECT_ROOT / "algorithms" / "sam" / "training_data").resolve()
TRAIN_JSON = (DATASET_DIR / "train.json").resolve()
VAL_JSON = (DATASET_DIR / "val.json").resolve()
PROBE_SET_JSON = (DATASET_DIR / "probe_set.json").resolve()

COLAB_ROOT = "/content/"


def _resolve_project_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        resolved = path.resolve()
    else:
        resolved = (PROJECT_ROOT / path).resolve()
    return resolved


def _project_rel(path: Path) -> Path:
    try:
        return path.resolve().relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise ValueError(f"Path is outside project root and cannot be zipped safely: {path}") from exc


def _to_colab_abs(path: Path) -> str:
    rel = _project_rel(path).as_posix()
    return f"{COLAB_ROOT}{rel}"


def _load_dataset(json_path: Path) -> list[dict[str, str]]:
    raw = json.loads(json_path.read_text())
    if not isinstance(raw, list):
        raise ValueError(f"{json_path} must contain a list.")

    items: list[dict[str, str]] = []
    for idx, entry in enumerate(raw):
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("image"), str)
            or not isinstance(entry.get("mask"), str)
        ):
            raise ValueError(f"Invalid dataset entry at index {idx} in {json_path}.")
        image_path = _resolve_project_path(entry["image"])
        mask_path = _resolve_project_path(entry["mask"])
        items.append({"image": str(image_path), "mask": str(mask_path)})
    return items


def _transform_dataset_for_colab(items: list[dict[str, str]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for item in items:
        image_path = Path(item["image"]).resolve()
        mask_path = Path(item["mask"]).resolve()
        out.append(
            {
                "image": _to_colab_abs(image_path),
                "mask": _to_colab_abs(mask_path),
            }
        )
    return out


def _collect_probe_references(probe: dict[str, Any]) -> list[Path]:
    refs: list[Path] = []
    positives = probe.get("positive_val", [])
    if isinstance(positives, list):
        for entry in positives:
            if isinstance(entry, dict):
                image = entry.get("image")
                mask = entry.get("mask")
                if isinstance(image, str):
                    refs.append(_resolve_project_path(image))
                if isinstance(mask, str):
                    refs.append(_resolve_project_path(mask))

    hard = probe.get("hard_negative", {})
    if isinstance(hard, dict):
        for category in ("park", "marina", "lakefront", "dense_residential"):
            entries = hard.get(category, [])
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if isinstance(entry, dict) and isinstance(entry.get("image"), str):
                    refs.append(_resolve_project_path(entry["image"]))
    return refs


def _transform_probe_for_colab(probe: dict[str, Any]) -> dict[str, Any]:
    def _walk(obj: Any) -> Any:
        if isinstance(obj, dict):
            transformed: dict[str, Any] = {}
            for k, v in obj.items():
                if k in {"image", "mask"} and isinstance(v, str):
                    transformed[k] = _to_colab_abs(_resolve_project_path(v))
                else:
                    transformed[k] = _walk(v)
            return transformed
        if isinstance(obj, list):
            return [_walk(x) for x in obj]
        return obj

    transformed_probe = _walk(probe)
    if not isinstance(transformed_probe, dict):
        raise ValueError("Probe set JSON must be an object.")
    return transformed_probe


def _collect_code_files() -> list[Path]:
    files: list[Path] = []
    files.extend(sorted((PROJECT_ROOT / "algorithms").rglob("*.py")))
    files.extend(sorted((PROJECT_ROOT / "inference").rglob("*.py")))
    files.extend(
        p.resolve()
        for p in [PROJECT_ROOT / "utils.py", PROJECT_ROOT / "pyproject.toml", PROJECT_ROOT / "README.md"]
        if p.exists()
    )
    deduped = sorted(set(p.resolve() for p in files))
    return deduped


def main() -> int:
    parser = argparse.ArgumentParser(description="Build colab_data.zip with dataset + code.")
    parser.add_argument(
        "--output",
        default="colab_data.zip",
        help="Output zip path (relative to project root or absolute).",
    )
    parser.add_argument(
        "--exclude-code",
        action="store_true",
        help="Only include dataset files (no algorithms/inference source files).",
    )
    parser.add_argument(
        "--exclude-probe-set",
        action="store_true",
        help="Do not include probe_set.json even if present.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print bundle contents without writing the zip file.",
    )
    args = parser.parse_args()

    output_zip = _resolve_project_path(args.output)

    if not TRAIN_JSON.exists() or not VAL_JSON.exists():
        print(f"Error: expected {TRAIN_JSON} and {VAL_JSON}", file=sys.stderr)
        return 1

    try:
        train_items = _load_dataset(TRAIN_JSON)
        val_items = _load_dataset(VAL_JSON)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    train_colab = _transform_dataset_for_colab(train_items)
    val_colab = _transform_dataset_for_colab(val_items)

    referenced_files = {
        Path(item["image"]).resolve()
        for item in train_items + val_items
    } | {
        Path(item["mask"]).resolve()
        for item in train_items + val_items
    }

    probe_payload: dict[str, Any] | None = None
    if not args.exclude_probe_set and PROBE_SET_JSON.exists():
        raw_probe = json.loads(PROBE_SET_JSON.read_text())
        if not isinstance(raw_probe, dict):
            print(f"Error: {PROBE_SET_JSON} must contain a JSON object.", file=sys.stderr)
            return 1
        try:
            probe_refs = _collect_probe_references(raw_probe)
            probe_payload = _transform_probe_for_colab(raw_probe)
        except ValueError as exc:
            print(f"Error transforming probe set paths: {exc}", file=sys.stderr)
            return 1
        referenced_files.update(path.resolve() for path in probe_refs)

    missing = sorted(p for p in referenced_files if not p.exists())
    if missing:
        print(f"Error: {len(missing)} referenced files not found:", file=sys.stderr)
        for path in missing[:10]:
            print(f"  {path}", file=sys.stderr)
        if len(missing) > 10:
            print(f"  ... and {len(missing) - 10} more", file=sys.stderr)
        return 1

    code_files: list[Path] = []
    if not args.exclude_code:
        code_files = _collect_code_files()

    if not args.dry_run:
        output_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(
                _project_rel(TRAIN_JSON).as_posix(),
                json.dumps(train_colab, indent=2),
            )
            zf.writestr(
                _project_rel(VAL_JSON).as_posix(),
                json.dumps(val_colab, indent=2),
            )
            if probe_payload is not None:
                zf.writestr(
                    _project_rel(PROBE_SET_JSON).as_posix(),
                    json.dumps(probe_payload, indent=2),
                )

            for file_path in sorted(referenced_files):
                zf.write(file_path, _project_rel(file_path).as_posix())

            for file_path in code_files:
                arcname = _project_rel(file_path).as_posix()
                if arcname in {
                    _project_rel(TRAIN_JSON).as_posix(),
                    _project_rel(VAL_JSON).as_posix(),
                    _project_rel(PROBE_SET_JSON).as_posix() if PROBE_SET_JSON.exists() else "",
                }:
                    continue
                zf.write(file_path, arcname)
    print(f"Train items: {len(train_items)}")
    print(f"Val items:   {len(val_items)}")
    print(f"Referenced image/mask files: {len(referenced_files)}")
    print(f"Included code files: {len(code_files)}")
    print(f"Included probe set: {probe_payload is not None}")
    if args.dry_run:
        print("\nDry run complete. Zip not written.")
    else:
        size_mb = output_zip.stat().st_size / (1024 * 1024)
        print(f"\nCreated {output_zip}")
        print(f"Size: {size_mb:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
