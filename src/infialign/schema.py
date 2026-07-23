from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from typing import Any, Mapping

from .errors import ConfigurationError, SchemaError

SCHEMA_VERSION = "1.0"
DOMAINS = {"math", "code", "science", "general"}
OPTIONAL_FIELDS = (
    "classification",
    "complexity",
    "difficulty",
    "reference_answer",
    "semantic_cluster",
    "validator_route",
    "response_token_length",
)


def get_nested(record: Mapping[str, Any], field_path: str) -> Any:
    value: Any = record
    for component in field_path.split("."):
        if not isinstance(value, Mapping) or component not in value:
            return None
        value = value[component]
    return value


def stable_example_id(source_id: str, problem: str, response: str) -> str:
    payload = json.dumps(
        [source_id, problem.strip(), response.strip()],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def infer_validator_route(domain: str, reference_answer: Any) -> str:
    if domain == "math" and reference_answer not in (None, ""):
        return "math"
    if domain == "code":
        return "code"
    if domain in {"science", "general"}:
        return "llm"
    return "format"


def canonicalize_record(
    record: Mapping[str, Any], source: Mapping[str, Any]
) -> dict[str, Any]:
    source_name = str(source.get("name", "")).strip()
    if not source_name:
        raise ConfigurationError("Every source requires a non-empty name")

    fields = source.get("fields", {})
    if not isinstance(fields, Mapping):
        raise ConfigurationError(f"Source {source_name}: fields must be an object")

    def mapped(name: str, default: Any = None) -> Any:
        field_path = fields.get(name)
        return get_nested(record, str(field_path)) if field_path else default

    problem = mapped("problem", record.get("problem"))
    response = mapped("response", record.get("response", ""))
    if problem is None:
        raise SchemaError(f"Source {source_name}: record has no mapped problem")

    problem = str(problem).strip()
    response = "" if response is None else str(response).strip()

    source_field = source.get("source_field")
    source_id_value = get_nested(record, str(source_field)) if source_field else source_name
    source_id = str(source_id_value or source_name).strip()

    domain_value = source.get("domain")
    if source.get("domain_field"):
        domain_value = get_nested(record, str(source["domain_field"]))
    if domain_value is None:
        domain_value = mapped("domain", record.get("domain"))
    domain = str(domain_value or "").strip().lower()
    if domain not in DOMAINS:
        raise SchemaError(
            f"Source {source_name}: domain must be one of {sorted(DOMAINS)}, got {domain!r}"
        )

    consumed_top_level = {
        str(path).split(".", maxsplit=1)[0]
        for path in fields.values()
        if isinstance(path, str) and path
    }
    metadata = deepcopy(record.get("metadata", {}))
    if not isinstance(metadata, dict):
        metadata = {"original_metadata": metadata}
    for key, value in record.items():
        if key not in consumed_top_level and key != "metadata":
            metadata.setdefault(key, deepcopy(value))

    raw_id = mapped("id", record.get("id", ""))
    raw_id_text = "" if raw_id is None else str(raw_id).strip()
    if raw_id_text:
        metadata.setdefault("original_id", raw_id_text)
    canonical_id = raw_id_text
    if canonical_id and bool(source.get("namespace_id", True)):
        canonical_id = f"{source_id}:{canonical_id}"
    canonical: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "id": canonical_id,
        "problem": problem,
        "response": response,
        "source_id": source_id,
        "domain": domain,
        "metadata": metadata,
    }

    for name in OPTIONAL_FIELDS:
        value = mapped(name, record.get(name))
        if value not in (None, ""):
            canonical[name] = deepcopy(value)

    if not canonical["id"]:
        canonical["id"] = stable_example_id(source_id, problem, response)
    if not canonical.get("validator_route"):
        canonical["validator_route"] = infer_validator_route(
            domain, canonical.get("reference_answer")
        )

    return canonical


def validate_canonical_record(record: Mapping[str, Any]) -> None:
    required = ("id", "problem", "response", "source_id", "domain")
    missing = [name for name in required if name not in record]
    if missing:
        raise SchemaError(f"Canonical record is missing fields: {', '.join(missing)}")
    empty = [
        name
        for name in ("id", "problem", "source_id")
        if not isinstance(record[name], str) or not record[name].strip()
    ]
    if empty:
        raise SchemaError(f"Canonical record has empty fields: {', '.join(empty)}")
    if record["domain"] not in DOMAINS:
        raise SchemaError(f"Unsupported canonical domain: {record['domain']!r}")
