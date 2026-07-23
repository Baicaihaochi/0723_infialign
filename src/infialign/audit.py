from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence

from .selection import response_token_length


ROUTING_STAGE_COLUMNS = {
    "02_annotated": "annotated_count",
    "05_candidate_union": "candidate_count",
    "07_ranked": "ranked_count",
    "08_verified": "verified_count",
    "09_decontaminated": "final_count",
}


def percentile(values: Sequence[int], probability: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


def summarize_group(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    lengths = [response_token_length(record) for record in records]
    return {
        "count": len(records),
        "mean_response_tokens": round(sum(lengths) / len(lengths), 3) if lengths else 0.0,
        "median_response_tokens": percentile(lengths, 0.5),
        "p95_response_tokens": percentile(lengths, 0.95),
    }


def grouped_summary(
    records: Sequence[Mapping[str, Any]], field: str
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        groups[str(record.get(field, "Unknown"))].append(record)
    return {name: summarize_group(items) for name, items in sorted(groups.items())}


def summarize_stage(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "overall": summarize_group(records),
        "by_source": grouped_summary(records, "source_id"),
        "by_domain": grouped_summary(records, "domain"),
        "by_category": grouped_summary(records, "classification"),
        "by_semantic_cluster": grouped_summary(records, "semantic_cluster"),
        "by_validator_route": grouped_summary(records, "validator_route"),
    }


def _route_key(record: Mapping[str, Any]) -> tuple[str, str, str, str, str]:
    return (
        str(record.get("source_id", "Unknown")),
        str(record.get("domain", "Unknown")),
        str(record.get("classification", "Unknown")),
        str(record.get("semantic_cluster", "Unknown")),
        str(record.get("validator_route", "Unknown")),
    )


def _routing_rows(
    counts: Mapping[tuple[str, str, str, str, str], Counter[str]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, row_counts in sorted(counts.items()):
        rows.append(
            {
                "source_id": key[0],
                "domain": key[1],
                "classification": key[2],
                "semantic_cluster": key[3],
                "validator_route": key[4],
                **{
                    column: int(row_counts[column])
                    for column in ROUTING_STAGE_COLUMNS.values()
                },
            }
        )
    return rows


class PipelineAuditAccumulator:
    """Retain stage statistics rather than all stage datasets in memory."""

    def __init__(self) -> None:
        self.stage_order: list[str] = []
        self.stage_counts: dict[str, int] = {}
        self.stage_summaries: dict[str, Any] = {}
        self.routing_counts: dict[
            tuple[str, str, str, str, str], Counter[str]
        ] = defaultdict(Counter)

    def add_stage(
        self, name: str, records: Sequence[Mapping[str, Any]]
    ) -> None:
        if name in self.stage_counts:
            raise ValueError(f"Audit stage was registered twice: {name}")
        self.stage_order.append(name)
        self.stage_counts[name] = len(records)
        self.stage_summaries[name] = summarize_stage(records)
        column = ROUTING_STAGE_COLUMNS.get(name)
        if column:
            for record in records:
                self.routing_counts[_route_key(record)][column] += 1

    def build(
        self,
        *,
        filter_rejections: Sequence[Mapping[str, Any]],
        duplicate_records: Sequence[Mapping[str, Any]],
        validation_records: Sequence[Mapping[str, Any]],
        contamination_records: Sequence[Mapping[str, Any]],
        contamination_stats: Mapping[str, Any],
        final_cluster_count: int,
    ) -> dict[str, Any]:
        validation_by_route: dict[str, Counter[str]] = defaultdict(Counter)
        for entry in validation_records:
            route = str(entry.get("route", "Unknown"))
            validation_by_route[route]["candidates"] += 1
            validation_by_route[route]["valid"] += int(bool(entry.get("valid")))
            validation_by_route[route]["rejected"] += int(not bool(entry.get("valid")))
            validation_by_route[route]["regenerations"] += int(
                entry.get("regenerations", 0)
            )

        return {
            "stage_order": self.stage_order,
            "stage_counts": self.stage_counts,
            "stages": self.stage_summaries,
            "filter_reasons": dict(
                sorted(Counter(str(item["reason"]) for item in filter_rejections).items())
            ),
            "deduplication": {
                "duplicates": len(duplicate_records),
                "reason_counts": dict(
                    sorted(
                        Counter(
                            str(item["reason"]) for item in duplicate_records
                        ).items()
                    )
                ),
            },
            "validation_by_route": {
                route: dict(counts)
                for route, counts in sorted(validation_by_route.items())
            },
            "decontamination": dict(contamination_stats),
            "contamination_match_records": len(contamination_records),
            "final_semantic_cluster_count": final_cluster_count,
            "routing_data_flow": _routing_rows(self.routing_counts),
        }
