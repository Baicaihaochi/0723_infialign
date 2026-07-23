from __future__ import annotations

from typing import Any, Mapping

from .errors import OptionalDependencyError
from .taxonomy import TAXONOMIES, classification_prompt, parse_classification


def normalize_existing_classifications(records: list[dict[str, Any]]) -> list[str]:
    unknown_ids: list[str] = []
    for record in records:
        raw = str(record.get("classification", ""))
        normalized = parse_classification(raw, str(record["domain"])) if raw else "Unknown"
        record["classification"] = normalized
        if normalized == "Unknown":
            unknown_ids.append(str(record["id"]))
    return unknown_ids


def classify_with_vllm(
    records: list[dict[str, Any]], config: Mapping[str, Any]
) -> list[str]:
    try:
        from vllm import LLM, SamplingParams
    except ImportError as error:
        raise OptionalDependencyError(
            "LLM classification requires the 'classification' optional dependency"
        ) from error

    model = str(config.get("model", "")).strip()
    if not model:
        raise ValueError("classification.model is required when classification is enabled")

    pending = [
        record
        for record in records
        if parse_classification(
            str(record.get("classification", "")), str(record["domain"])
        )
        == "Unknown"
    ]
    if not pending:
        return []

    llm = LLM(
        model=model,
        tensor_parallel_size=int(config.get("tensor_parallel_size", 1)),
        trust_remote_code=bool(config.get("trust_remote_code", False)),
    )
    sampling = SamplingParams(
        temperature=float(config.get("temperature", 0.0)),
        top_p=float(config.get("top_p", 0.9)),
        max_tokens=int(config.get("max_tokens", 256)),
        stop=["<|im_start|>", "<|im_end|>", "<|endoftext|>"],
        skip_special_tokens=True,
    )
    prompts = [
        classification_prompt(str(record["problem"]), str(record["domain"]))
        for record in pending
    ]
    outputs = llm.generate(prompts, sampling)

    unknown_ids: list[str] = []
    for record, output in zip(pending, outputs, strict=True):
        raw = output.outputs[0].text.strip()
        record["classification_raw"] = raw
        record["classification"] = parse_classification(raw, str(record["domain"]))
        if record["classification"] == "Unknown":
            unknown_ids.append(str(record["id"]))
    return unknown_ids


def ensure_classifications(
    records: list[dict[str, Any]], config: Mapping[str, Any]
) -> list[str]:
    unknown = normalize_existing_classifications(records)
    if unknown and bool(config.get("enabled", False)):
        unknown = classify_with_vllm(records, config)
    if unknown and bool(config.get("fail_on_unknown", True)):
        preview = ", ".join(unknown[:5])
        raise ValueError(
            f"{len(unknown)} records have no recognized category; first ids: {preview}"
        )
    return unknown


def taxonomy_sizes() -> dict[str, int]:
    return {domain: len(labels) for domain, labels in TAXONOMIES.items()}
