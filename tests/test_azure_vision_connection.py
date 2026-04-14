#!/usr/bin/env python3

import base64
import json
import mimetypes
import sys
import time

import boto3
from botocore.exceptions import ClientError, NoCredentialsError
from dotenv import load_dotenv

from utils import (
    get_bedrock_region,
    get_bedrock_runtime_client,
    get_bedrock_vision_model_id,
    get_required_env,
    get_tiles_dir_for_ward,
    list_tile_images_for_ward,
)

load_dotenv()

def invoke_bedrock(client, model_id: str, payload: dict) -> dict:
    response = client.invoke_model(
        modelId=model_id,
        body=json.dumps(payload),
        contentType="application/json",
    )
    return json.loads(response["body"].read())


def extract_text(response_body: dict) -> str:
    parts = []
    for block in response_body.get("content", []):
        if block.get("type") == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
    return "\n".join(parts).strip()


def main() -> int:
    print("AWS Bedrock Vision Connectivity Test")
    print("-" * 32)

    try:
        access_key = get_required_env("AWS_BEDROCK_ACCESS_KEY_ID")
        secret_key = get_required_env("AWS_BEDROCK_SECRET_ACCESS_KEY")
        region = get_bedrock_region()
        model_id = get_bedrock_vision_model_id()
        client = get_bedrock_runtime_client()
        ward_number = get_required_env("WARD_NUMBER")
    except ValueError as exc:
        print(f"[FAIL] Environment: {exc}", file=sys.stderr)
        return 1

    tile_candidates = list_tile_images_for_ward(ward_number)
    if not tile_candidates:
        print(
            (
                "[FAIL] No tile image found for vision test. "
                "Expected canonical location output/ward_<n>/tiles/."
            ),
            file=sys.stderr,
        )
        return 1
    test_image_path = tile_candidates[0]
    media_type = mimetypes.guess_type(str(test_image_path))[0] or "image/png"
    image_b64 = base64.b64encode(test_image_path.read_bytes()).decode("utf-8")

    print(f"[OK] Region: {region}")
    print(f"[OK] Model ID: {model_id}")
    print(f"[OK] Access key present: yes (length={len(access_key)})")
    print(f"[OK] Secret key present: yes (length={len(secret_key)})")
    print(f"[OK] Canonical tiles dir: {get_tiles_dir_for_ward(ward_number)}")
    print(f"[OK] Vision test image: {test_image_path}")

    # Optional metadata check: confirm IMAGE is listed for the configured model.
    try:
        meta_client = boto3.client(
            "bedrock",
            region_name=region,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
        )
        model_meta = None
        meta_resp = meta_client.list_foundation_models(byProvider="Anthropic", byOutputModality="TEXT")
        for summary in meta_resp.get("modelSummaries", []):
            if summary.get("modelId") == model_id:
                model_meta = summary
                break
        if model_meta:
            print(f"[OK] Input modalities: {model_meta.get('inputModalities')}")
    except Exception:
        # Non-fatal: runtime invocation below is the authoritative check.
        pass

    # Check 1: basic text completion connectivity/auth.
    text_payload = {
        "anthropic_version": "bedrock-2023-05-31",
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": 'Return exactly: {"ok": true, "mode": "text"}'}],
            }
        ],
        "max_tokens": 128,
        "temperature": 0,
    }

    started = time.perf_counter()
    try:
        text_response_body = invoke_bedrock(client, model_id, text_payload)
        elapsed = time.perf_counter() - started
        text_response = extract_text(text_response_body)
        print(f"[OK] Text request succeeded in {elapsed:.2f}s")
        print(f"[INFO] Text response preview: {text_response[:200]}")
    except NoCredentialsError:
        print("[FAIL] AWS credentials not found.", file=sys.stderr)
        return 1
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "Unknown")
        msg = exc.response.get("Error", {}).get("Message", str(exc))
        print(f"[FAIL] Text request failed: {code} - {msg}", file=sys.stderr)
        return 1

    # Check 2: vision input acceptance with a real tile image.
    vision_payload = {
        "anthropic_version": "bedrock-2023-05-31",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "You are given a satellite image. "
                            'Return exactly: {"ok": true, "mode": "vision"}'
                        ),
                    },
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": image_b64,
                        },
                    },
                ],
            },
        ],
        "max_tokens": 128,
        "temperature": 0,
    }

    started = time.perf_counter()
    try:
        vision_response_body = invoke_bedrock(client, model_id, vision_payload)
        elapsed = time.perf_counter() - started
        vision_response = extract_text(vision_response_body)
        print(f"[OK] Vision request succeeded in {elapsed:.2f}s")
        print(f"[INFO] Vision response preview: {vision_response[:200]}")
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "Unknown")
        msg = exc.response.get("Error", {}).get("Message", str(exc))
        print(f"[FAIL] Vision request failed: {code} - {msg}", file=sys.stderr)
        return 1

    print("[PASS] Bedrock credentials, model connection, and image-input path are working.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
