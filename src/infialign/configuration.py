from __future__ import annotations

from collections import Counter
from typing import Any, Mapping

from .errors import ConfigurationError


REQUIRED_SECTIONS = (
    "sources",
    "length",
    "classification",
    "semantic",
    "selection",
    "deduplication",
    "validation",
    "decontamination",
    "curriculum",
    "output",
)


def _nonnegative_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigurationError(f"{label} must be a non-negative integer")
    return value


def _positive_integer(value: Any, label: str) -> int:
    parsed = _nonnegative_integer(value, label)
    if parsed == 0:
        raise ConfigurationError(f"{label} must be positive")
    return parsed


def validate_pipeline_config(config: Mapping[str, Any]) -> None:
    """Fail early on structural mistakes that otherwise surface late in a run."""

    missing = [section for section in REQUIRED_SECTIONS if section not in config]
    if missing:
        raise ConfigurationError(
            "Configuration is missing required sections: " + ", ".join(missing)
        )

    sources = config.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ConfigurationError("sources must be a non-empty array")
    source_names: list[str] = []
    for index, source in enumerate(sources):
        if not isinstance(source, Mapping):
            raise ConfigurationError(f"sources[{index}] must be an object")
        name = str(source.get("name", "")).strip()
        path = str(source.get("path", "")).strip()
        fields = source.get("fields")
        if not name or not path:
            raise ConfigurationError(f"sources[{index}] requires non-empty name and path")
        if not isinstance(fields, Mapping) or not fields.get("problem"):
            raise ConfigurationError(f"Source {name}: fields.problem is required")
        if "response" not in fields:
            raise ConfigurationError(f"Source {name}: fields.response is required")
        if not source.get("domain") and not source.get("domain_field"):
            raise ConfigurationError(f"Source {name}: set domain or domain_field")
        source_names.append(name)
    duplicates = sorted(name for name, count in Counter(source_names).items() if count > 1)
    if duplicates:
        raise ConfigurationError("Source names must be unique: " + ", ".join(duplicates))

    length = config.get("length")
    if not isinstance(length, Mapping) or length.get("mode") not in {
        "precomputed",
        "whitespace",
        "huggingface",
    }:
        raise ConfigurationError(
            "length.mode must be precomputed, whitespace, or huggingface"
        )
    if length.get("mode") == "huggingface" and not str(length.get("model", "")).strip():
        raise ConfigurationError("length.model is required in huggingface mode")

    semantic = config.get("semantic")
    if not isinstance(semantic, Mapping):
        raise ConfigurationError("semantic must be an object")
    if "encoding_chunk_size" in semantic:
        _positive_integer(
            semantic["encoding_chunk_size"], "semantic.encoding_chunk_size"
        )

    selection = config.get("selection")
    if not isinstance(selection, Mapping):
        raise ConfigurationError("selection must be an object")
    for key in ("category_budget", "semantic_budget"):
        if key not in selection:
            raise ConfigurationError(f"selection.{key} is required")
        _nonnegative_integer(selection[key], f"selection.{key}")
    has_final = "final_budget" in selection
    has_domains = "domain_budgets" in selection
    if has_final == has_domains:
        raise ConfigurationError(
            "Specify exactly one of selection.final_budget and selection.domain_budgets"
        )
    if has_final:
        _nonnegative_integer(selection["final_budget"], "selection.final_budget")
    else:
        domain_budgets = selection["domain_budgets"]
        if not isinstance(domain_budgets, Mapping) or not domain_budgets:
            raise ConfigurationError("selection.domain_budgets must be a non-empty object")
        for domain, budget in domain_budgets.items():
            _nonnegative_integer(budget, f"selection.domain_budgets.{domain}")

    deduplication = config.get("deduplication")
    if not isinstance(deduplication, Mapping):
        raise ConfigurationError("deduplication must be an object")
    if "ngram_size" in deduplication:
        _positive_integer(deduplication["ngram_size"], "deduplication.ngram_size")
    for section_name, key in (
        ("deduplication", "index_backend"),
        ("decontamination", "lexical_index_backend"),
    ):
        section = config.get(section_name, {})
        if isinstance(section, Mapping) and key in section and section[key] not in {
            "memory",
            "sqlite",
        }:
            raise ConfigurationError(f"{section_name}.{key} must be memory or sqlite")

    decontamination = config.get("decontamination")
    if not isinstance(decontamination, Mapping):
        raise ConfigurationError("decontamination must be an object")
    if "ngram_size" in decontamination:
        _positive_integer(
            decontamination["ngram_size"], "decontamination.ngram_size"
        )
    if "match_preview_chars" in decontamination:
        _nonnegative_integer(
            decontamination["match_preview_chars"],
            "decontamination.match_preview_chars",
        )

    output = config.get("output")
    if not isinstance(output, Mapping):
        raise ConfigurationError("output must be an object")
    for key in ("directory", "dataset_name"):
        if not str(output.get(key, "")).strip():
            raise ConfigurationError(f"output.{key} is required")
