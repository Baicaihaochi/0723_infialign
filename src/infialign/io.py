from __future__ import annotations

import gzip
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, TextIO

from .errors import ConfigurationError


def _data_suffix(path: Path) -> str:
    suffixes = [suffix.lower() for suffix in path.suffixes]
    if suffixes[-2:] == [".jsonl", ".gz"]:
        return ".jsonl.gz"
    if suffixes[-2:] == [".json", ".gz"]:
        return ".json.gz"
    return path.suffix.lower()


def _open_text(path: Path) -> TextIO:
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def iter_records(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield JSON records without first duplicating a JSONL source in memory."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Data file does not exist: {source}")

    suffix = _data_suffix(source)
    if suffix in {".jsonl", ".jsonl.gz"}:
        with _open_text(source) as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON at {source}:{line_number}: {error.msg}"
                    ) from error
                if not isinstance(value, dict):
                    raise ValueError(
                        f"Expected an object at {source}:{line_number}, got {type(value).__name__}"
                    )
                yield value
        return

    if suffix in {".json", ".json.gz"}:
        with _open_text(source) as handle:
            value = json.load(handle)
        if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
            raise ValueError(f"Expected a JSON array of objects: {source}")
        yield from value
        return

    raise ValueError(
        f"Unsupported data format for {source}; use .json, .jsonl, .json.gz, or .jsonl.gz"
    )


def load_records(path: str | Path) -> list[dict[str, Any]]:
    return list(iter_records(path))


def _atomic_text_write(path: Path, writer: Any) -> Any:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", text=True
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            result = writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        return result
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def save_records(records: Iterable[dict[str, Any]], path: str | Path) -> dict[str, Any]:
    destination = Path(path)

    if destination.suffix.lower() == ".jsonl":
        def write_jsonl(handle: Any) -> tuple[int, str]:
            count = 0
            digest = hashlib.sha256()
            for record in records:
                serialized = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
                handle.write(serialized)
                digest.update(serialized.encode("utf-8"))
                count += 1
            return count, digest.hexdigest()

        count, digest = _atomic_text_write(destination, write_jsonl)
        return {
            "path": str(destination),
            "records": count,
            "bytes": destination.stat().st_size,
            "sha256": digest,
        }

    if destination.suffix.lower() == ".json":
        materialized = records if isinstance(records, list) else list(records)
        _atomic_text_write(
            destination,
            lambda handle: json.dump(materialized, handle, ensure_ascii=False, indent=2),
        )
        return file_artifact(destination, records=len(materialized))

    raise ValueError(f"Unsupported output format for {destination}; use .json or .jsonl")


def save_json(value: Any, path: str | Path) -> dict[str, Any]:
    destination = Path(path)
    _atomic_text_write(
        destination,
        lambda handle: json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True),
    )
    return file_artifact(destination)


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_artifact(path: str | Path, *, records: int | None = None) -> dict[str, Any]:
    source = Path(path)
    result: dict[str, Any] = {
        "path": str(source),
        "bytes": source.stat().st_size,
        "sha256": file_sha256(source),
    }
    if records is not None:
        result["records"] = records
    return result


def stable_json_sha256(value: Mapping[str, Any] | list[Any]) -> str:
    serialized = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ConfigurationError("The top-level configuration must be a JSON object")
    return value, config_path.parent


def resolve_path(value: str | Path, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base_dir / path).resolve()
