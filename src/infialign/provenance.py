from __future__ import annotations

import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from . import __version__
from .io import file_sha256, save_json, stable_json_sha256


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def source_artifact(
    source: Mapping[str, Any], path: Path, *, hash_file: bool
) -> dict[str, Any]:
    stat = path.stat()
    digest = file_sha256(path) if hash_file else None
    current = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (current.st_size, current.st_mtime_ns):
        raise RuntimeError(f"Source changed while it was being fingerprinted: {path}")
    artifact: dict[str, Any] = {
        "name": str(source["name"]),
        "path": str(path),
        "bytes": stat.st_size,
        "modified_time_ns": stat.st_mtime_ns,
        "sha256": digest,
    }
    for field in ("license", "citation", "version"):
        if source.get(field):
            artifact[field] = source[field]
    return artifact


def new_run_manifest(
    config: Mapping[str, Any], *, config_path: str | None = None
) -> dict[str, Any]:
    return {
        "manifest_version": "1.0",
        "pipeline_version": __version__,
        "status": "running",
        "started_at_utc": utc_now(),
        "completed_at_utc": None,
        "config_path": config_path,
        "config_sha256": stable_json_sha256(dict(config)),
        "runtime": {
            "python": sys.version.split()[0],
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
        },
        "sources": [],
        "stages": {},
        "artifacts": {},
    }


def save_manifest(manifest: Mapping[str, Any], path: Path) -> None:
    save_json(dict(manifest), path)
