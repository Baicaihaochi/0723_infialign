from __future__ import annotations

from functools import lru_cache
from typing import Any, Mapping, Sequence

from .errors import ConfigurationError, OptionalDependencyError


@lru_cache(maxsize=4)
def _load_tokenizer(model: str, trust_remote_code: bool, use_fast: bool) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise OptionalDependencyError(
            "Hugging Face token counting requires the 'tokenization' optional dependency"
        ) from error
    return AutoTokenizer.from_pretrained(
        model,
        trust_remote_code=trust_remote_code,
        use_fast=use_fast,
    )


def _batched(items: Sequence[str], batch_size: int) -> list[Sequence[str]]:
    return [items[index : index + batch_size] for index in range(0, len(items), batch_size)]


def annotate_response_token_lengths(
    records: list[dict[str, Any]],
    config: Mapping[str, Any],
    *,
    force: bool = False,
) -> None:
    """Populate response_token_length with an explicit, reproducible counting rule."""

    mode = str(config.get("mode", "precomputed")).strip().lower()
    pending = [record for record in records if force or "response_token_length" not in record]
    if not pending:
        return

    if mode == "precomputed":
        missing = [str(record["id"]) for record in pending if "response_token_length" not in record]
        if missing:
            preview = ", ".join(missing[:5])
            raise ConfigurationError(
                "length.mode='precomputed' requires response_token_length on every record; "
                f"missing for {len(missing)} records, beginning with {preview}"
            )
        for record in pending:
            value = record["response_token_length"]
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ConfigurationError(
                    f"Record {record['id']}: response_token_length must be a non-negative integer"
                )
        return

    if mode == "whitespace":
        for record in pending:
            record["response_token_length"] = len(str(record.get("response", "")).split())
        return

    if mode != "huggingface":
        raise ConfigurationError(
            "length.mode must be one of 'precomputed', 'whitespace', or 'huggingface'"
        )

    model = str(config.get("model", "")).strip()
    if not model:
        raise ConfigurationError("length.model is required when length.mode='huggingface'")
    batch_size = int(config.get("batch_size", 256))
    if batch_size < 1:
        raise ConfigurationError("length.batch_size must be positive")
    tokenizer = _load_tokenizer(
        model,
        bool(config.get("trust_remote_code", False)),
        bool(config.get("use_fast", True)),
    )
    texts = [str(record.get("response", "")) for record in pending]
    lengths: list[int] = []
    for batch in _batched(texts, batch_size):
        encoded = tokenizer(
            list(batch),
            add_special_tokens=False,
            truncation=False,
            return_length=True,
        )
        lengths.extend(int(value) for value in encoded["length"])
    for record, length in zip(pending, lengths, strict=True):
        record["response_token_length"] = length

