#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError as error:
    raise SystemExit(
        "pyarrow is required; install train-scripts/rl/requirements-data.txt"
    ) from error


REQUIRED_COLUMNS = {"data_source", "prompt", "ability", "reward_model", "extra_info"}


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def prompt_key(row: dict[str, Any]) -> str:
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or not prompt:
        raise ValueError("Every row must contain a non-empty prompt message list")
    for message in prompt:
        if not isinstance(message, dict) or not str(message.get("role", "")).strip():
            raise ValueError("Every prompt message requires a role")
        if not isinstance(message.get("content"), str) or not message["content"].strip():
            raise ValueError("Every prompt message requires non-empty string content")
    return canonical_json(prompt)


def ground_truth(row: dict[str, Any]) -> str:
    reward = row.get("reward_model")
    if not isinstance(reward, dict):
        raise ValueError("reward_model must be a struct")
    answer = reward.get("ground_truth")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("reward_model.ground_truth must be a non-empty string")
    return answer.strip()


def iter_rows(parquet_file: pq.ParquetFile, batch_size: int) -> Iterable[dict[str, Any]]:
    for batch in parquet_file.iter_batches(batch_size=batch_size):
        yield from batch.to_pylist()


def prepare_split(
    input_path: Path,
    output_path: Path,
    *,
    split: str,
    batch_size: int,
) -> tuple[dict[str, Any], set[str]]:
    parquet_file = pq.ParquetFile(input_path)
    columns = set(parquet_file.schema_arrow.names)
    missing = sorted(REQUIRED_COLUMNS - columns)
    if missing:
        raise ValueError(f"{input_path}: missing required columns: {', '.join(missing)}")

    seen_answers: dict[str, str] = {}
    selected_rows: list[dict[str, Any]] = []
    input_rows = 0
    duplicate_rows = 0
    for row in iter_rows(parquet_file, batch_size):
        input_rows += 1
        key = prompt_key(row)
        answer = ground_truth(row)
        previous_answer = seen_answers.get(key)
        if previous_answer is not None and previous_answer != answer:
            prompt_hash = hashlib.sha256(key.encode("utf-8")).hexdigest()
            raise ValueError(
                f"{input_path}: prompt {prompt_hash} has conflicting ground truths"
            )
        if previous_answer is not None:
            duplicate_rows += 1
            continue
        seen_answers[key] = answer
        selected_rows.append(row)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=output_path.parent, prefix=f".{output_path.name}.", suffix=".tmp"
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        table = pa.Table.from_pylist(selected_rows, schema=parquet_file.schema_arrow)
        pq.write_table(table, temporary_path, compression="zstd")
        os.replace(temporary_path, output_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    prompt_hashes = {
        hashlib.sha256(key.encode("utf-8")).hexdigest() for key in seen_answers
    }
    report = {
        "split": split,
        "input_path": str(input_path.resolve()),
        "input_sha256": file_sha256(input_path),
        "input_rows": input_rows,
        "unique_prompts": len(seen_answers),
        "duplicate_rows": duplicate_rows,
        "duplicate_fraction": round(duplicate_rows / input_rows, 8) if input_rows else 0.0,
        "output_path": str(output_path.resolve()),
        "output_sha256": file_sha256(output_path),
        "output_rows": len(selected_rows),
    }
    return report, prompt_hashes


def atomic_save_json(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", text=True
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate and deterministically deduplicate verl-format DAPO data."
    )
    parser.add_argument("--train-input", type=Path, required=True)
    parser.add_argument("--val-input", type=Path, required=True)
    parser.add_argument("--train-output", type=Path, required=True)
    parser.add_argument("--val-output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8192)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")
    for path in (args.train_input, args.val_input):
        if not path.is_file():
            raise SystemExit(f"Input file does not exist: {path}")

    train_report, train_prompts = prepare_split(
        args.train_input,
        args.train_output,
        split="train",
        batch_size=args.batch_size,
    )
    val_report, val_prompts = prepare_split(
        args.val_input,
        args.val_output,
        split="validation",
        batch_size=args.batch_size,
    )
    overlap = sorted(train_prompts & val_prompts)
    manifest = {
        "format_version": "1.0",
        "deduplication_key": "canonical prompt message list",
        "train": train_report,
        "validation": val_report,
        "train_validation_prompt_overlap": len(overlap),
        "overlap_sha256_preview": overlap[:20],
    }
    atomic_save_json(manifest, args.manifest)
    if overlap:
        raise SystemExit(
            f"Found {len(overlap)} train-validation prompt overlaps; details are in {args.manifest}"
        )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
