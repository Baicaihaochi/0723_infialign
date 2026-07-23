from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping


CONTROL_CHARACTER_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass(frozen=True)
class FilterDecision:
    keep: bool
    reason: str


def ascii_letter_ratio(text: str) -> float:
    alphabetic = [character for character in text if character.isalpha()]
    if not alphabetic:
        return 1.0
    ascii_letters = sum(
        1 for character in alphabetic if "a" <= character.lower() <= "z"
    )
    return ascii_letters / len(alphabetic)


def check_record(record: Mapping[str, Any], config: Mapping[str, Any]) -> FilterDecision:
    problem = str(record.get("problem", "")).strip()
    response = str(record.get("response", "")).strip()

    if len(problem) < int(config.get("min_problem_chars", 1)):
        return FilterDecision(False, "empty_or_short_problem")
    if not response and not bool(config.get("allow_missing_response", False)):
        return FilterDecision(False, "missing_response")
    if response and len(response) < int(config.get("min_response_chars", 1)):
        return FilterDecision(False, "short_response")
    if len(problem) > int(config.get("max_problem_chars", 200_000)):
        return FilterDecision(False, "overlong_problem")
    if len(response) > int(config.get("max_response_chars", 2_000_000)):
        return FilterDecision(False, "overlong_response")
    if CONTROL_CHARACTER_RE.search(problem) or CONTROL_CHARACTER_RE.search(response):
        return FilterDecision(False, "control_character")

    if bool(config.get("english_only", False)):
        combined = f"{problem}\n{response}"
        alphabetic_count = sum(character.isalpha() for character in combined)
        minimum_letters = int(config.get("language_min_letters", 20))
        threshold = float(config.get("min_ascii_letter_ratio", 0.7))
        if alphabetic_count >= minimum_letters and ascii_letter_ratio(combined) < threshold:
            return FilterDecision(False, "non_english_by_ascii_ratio")

    return FilterDecision(True, "kept")


def filter_records(
    records: list[dict[str, Any]], config: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for record in records:
        decision = check_record(record, config)
        if decision.keep:
            kept.append(record)
        else:
            rejected.append({"id": record.get("id"), "reason": decision.reason})
    return kept, rejected

