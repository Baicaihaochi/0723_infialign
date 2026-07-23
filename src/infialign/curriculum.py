from __future__ import annotations

import math
from typing import Any, Mapping

from .errors import ConfigurationError


def build_curriculum(
    records: list[dict[str, Any]], config: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not bool(config.get("enabled", True)):
        return records, records
    fraction = float(config.get("phase1_fraction", 0.7))
    if not 0 < fraction <= 1:
        raise ConfigurationError("curriculum.phase1_fraction must be in (0, 1]")

    difficulty_field = str(config.get("difficulty_field", "difficulty"))
    difficulty_order = list(
        config.get("difficulty_order", ["easy", "medium", "hard", "expert"])
    )
    rank = {str(label).strip().lower(): index for index, label in enumerate(difficulty_order)}
    preferred_domains = {
        str(domain) for domain in config.get("preferred_domains", ["math", "code"])
    }
    strict = bool(config.get("require_difficulty", True))

    missing = [record["id"] for record in records if difficulty_field not in record]
    if missing and strict:
        preview = ", ".join(str(identifier) for identifier in missing[:5])
        raise ConfigurationError(
            f"{len(missing)} final records lack {difficulty_field!r}; first ids: {preview}"
        )

    def key(record: Mapping[str, Any]) -> tuple[int, int, str]:
        raw = str(record.get(difficulty_field, "")).strip().lower()
        difficulty_rank = rank.get(raw, len(rank))
        domain_rank = 0 if record.get("domain") in preferred_domains else 1
        return difficulty_rank, domain_rank, str(record["id"])

    target = min(
        len(records),
        max(1, math.floor(len(records) * fraction)) if records else 0,
    )
    phase1 = sorted(records, key=key)[:target]
    return phase1, records
