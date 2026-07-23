#!/usr/bin/env python3
"""Forward one canonical code record to an isolated execution service."""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any


def fail(message: str) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(1)


def main() -> None:
    endpoint = os.environ.get("CODE_SANDBOX_URL", "").strip()
    if not endpoint:
        fail("CODE_SANDBOX_URL is required")
    try:
        record = json.load(sys.stdin)
    except json.JSONDecodeError as error:
        fail(f"invalid input JSON: {error}")
    if not isinstance(record, dict):
        fail("input must be a JSON object")

    payload = json.dumps(
        {
            "id": record.get("id"),
            "problem": record.get("problem"),
            "response": record.get("response"),
            "metadata": record.get("metadata", {}),
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("CODE_SANDBOX_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            result: Any = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
        fail(f"sandbox request failed: {error}")

    if not isinstance(result, dict) or not isinstance(result.get("valid"), bool):
        fail("sandbox response must contain a boolean 'valid' field")
    output = {
        "valid": result["valid"],
        "reason": str(result.get("reason", "sandbox_result")),
        "details": result.get("details") if isinstance(result.get("details"), dict) else None,
    }
    json.dump(output, sys.stdout, ensure_ascii=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()

