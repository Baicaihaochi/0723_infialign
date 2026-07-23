from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .ngram_index import NGramIndex
from .selection import response_token_length

COMMON_TEMPLATE_PATTERNS = (
    r"Can you predict a feasible input without writing any code\?.*?not copy spans of code directly",
    r"-*\s*input(\s*format)?-*\s*-*\s*(each test.*|the first line.*|.*contains an integer.*|.*number of test cases.*)",
    r"-*input format-*\s*-*\s*the first line.*(number of test cases).*",
    r"-*input-*\s*-*\s*the first line.*(number of test cases).*",
    r"-*input-*\s*-*\s*each test contains multiple test cases.*",
    r"Note:The Input/Ouput format and Example given are used for system's internal purpose.*?not to write the full code\.",
    r"Can you predict the output without writing any code\?.*?as specified\.",
    r"Tip: Here is a reference code snippet for this question\..*?not copy spans of code directly\.",
    r"Note:\s*The Input/Ouput format and Example given are used for system's internal purpose.*?not to write the full code\.",
)


def normalize_prompt(text: str) -> str:
    normalized = text.strip()
    for pattern in COMMON_TEMPLATE_PATTERNS:
        normalized = re.sub(
            pattern,
            " ",
            normalized,
            flags=re.IGNORECASE | re.MULTILINE | re.DOTALL,
        )
    return " ".join(normalized.lower().split())


def word_ngrams(text: str, size: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    if len(words) < size:
        return [" ".join(words)]
    return [" ".join(words[index : index + size]) for index in range(len(words) - size + 1)]


def _priority(record: Mapping[str, Any]) -> tuple[int, int, str]:
    return (
        -len(record.get("coverage_views", [])),
        -response_token_length(record),
        str(record["id"]),
    )


def deduplicate_union(
    records: Sequence[dict[str, Any]],
    ngram_size: int = 20,
    reference_records: Iterable[Mapping[str, Any]] = (),
    *,
    index_backend: str = "memory",
    index_work_dir: str | Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if ngram_size < 1:
        raise ValueError("ngram_size must be positive")

    clean: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    with NGramIndex(
        index_backend,
        work_dir=index_work_dir,
        name="dedup",
    ) as index:
        for reference in reference_records:
            ngrams = word_ngrams(
                normalize_prompt(str(reference.get("problem", ""))), ngram_size
            )
            index.add_many(
                ngrams,
                {"id": str(reference.get("id", "reference")), "kind": "reference"},
            )

        for record in sorted(records, key=_priority):
            ngrams = word_ngrams(normalize_prompt(str(record["problem"])), ngram_size)
            match = index.find_first(ngrams)
            if match is not None:
                duplicates.append(
                    {
                        "id": record["id"],
                        "matched_id": match[1]["id"],
                        "matched_ngram": match[0],
                        "reason": "prompt_ngram_overlap",
                    }
                )
                continue
            clean.append(record)
            index.add_many(ngrams, {"id": str(record["id"]), "kind": "candidate"})
    return clean, duplicates
