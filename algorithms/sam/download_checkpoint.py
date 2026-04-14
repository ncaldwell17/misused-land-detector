#!/usr/bin/env python3

import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = os.getenv("SAM2_MODEL_NAME", "sam2_hiera_tiny")
CHECKPOINT_URL = f"https://dl.fbaipublicfiles.com/segment_anything_2/072824/{MODEL_NAME}.pt"
CHECKPOINT_DIR = (Path(__file__).resolve().parent / "checkpoints").resolve()
CHECKPOINT_PATH = (CHECKPOINT_DIR / f"{MODEL_NAME}.pt").resolve()
CHUNK_SIZE = 1024 * 1024


def _format_bytes(num_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB"]
    value = float(num_bytes)
    unit_idx = 0
    while value >= 1024.0 and unit_idx < len(units) - 1:
        value /= 1024.0
        unit_idx += 1
    return f"{value:.2f} {units[unit_idx]}"


def main() -> int:
    # Keep this for parity with other scripts that load from .env; not currently
    # used for configuration in this downloader.
    _ = os.getenv("WARD_NUMBER")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    if CHECKPOINT_PATH.exists():
        print(f"Checkpoint already exists, skipping: {CHECKPOINT_PATH}")
        print(f"Size: {CHECKPOINT_PATH.stat().st_size} bytes")
        return 0

    print(f"Downloading checkpoint from: {CHECKPOINT_URL}")
    print(f"Destination: {CHECKPOINT_PATH}")

    try:
        with requests.get(CHECKPOINT_URL, stream=True, timeout=60) as response:
            response.raise_for_status()
            total_size = int(response.headers.get("Content-Length", "0"))
            bytes_downloaded = 0

            with CHECKPOINT_PATH.open("wb") as output_file:
                for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                    if not chunk:
                        continue
                    output_file.write(chunk)
                    bytes_downloaded += len(chunk)
                    if total_size > 0:
                        percent = (bytes_downloaded / total_size) * 100.0
                        print(
                            f"Downloaded {bytes_downloaded}/{total_size} bytes "
                            f"({percent:.1f}%)"
                        )
                    else:
                        print(f"Downloaded {bytes_downloaded} bytes")
    except Exception as exc:
        if CHECKPOINT_PATH.exists():
            CHECKPOINT_PATH.unlink(missing_ok=True)
        print(f"Error downloading checkpoint: {exc}", file=sys.stderr)
        return 1

    final_size = CHECKPOINT_PATH.stat().st_size
    print(f"Download complete: {CHECKPOINT_PATH}")
    print(f"Final size: {final_size} bytes ({_format_bytes(final_size)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
