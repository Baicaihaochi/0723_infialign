from __future__ import annotations

import hashlib
from collections import defaultdict
from copy import deepcopy
from typing import Any, Callable, Hashable, Iterable, Mapping, Sequence


def response_token_length(record: Mapping[str, Any]) -> int:
    value = record.get("response_token_length")
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return len(str(record.get("response", "")).split())


def _ordered_groups(
    records: Iterable[dict[str, Any]],
    key: Callable[[dict[str, Any]], Hashable],
    sort_key: Callable[[dict[str, Any]], Any] | None = None,
) -> dict[Hashable, list[dict[str, Any]]]:
    groups: dict[Hashable, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[key(record)].append(record)
    priority = sort_key or (
        lambda item: (-response_token_length(item), str(item["id"]))
    )
    for items in groups.values():
        items.sort(key=priority)
    return dict(sorted(groups.items(), key=lambda pair: repr(pair[0])))


def balanced_select(
    records: Sequence[dict[str, Any]],
    budget: int,
    key: Callable[[dict[str, Any]], Hashable],
    sort_key: Callable[[dict[str, Any]], Any] | None = None,
) -> list[dict[str, Any]]:
    if budget < 0:
        raise ValueError("Selection budget must be non-negative")
    if budget >= len(records):
        return sorted(records, key=lambda item: str(item["id"]))

    groups = _ordered_groups(records, key, sort_key)
    offsets = {group: 0 for group in groups}
    selected: list[dict[str, Any]] = []
    while len(selected) < budget:
        made_progress = False
        for group, items in groups.items():
            offset = offsets[group]
            if offset >= len(items):
                continue
            selected.append(items[offset])
            offsets[group] += 1
            made_progress = True
            if len(selected) == budget:
                break
        if not made_progress:
            break
    return selected


def build_coverage_candidates(
    records: list[dict[str, Any]],
    category_budget: int,
    semantic_budget: int,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    def sampled_order(item: dict[str, Any]) -> tuple[str, str]:
        digest = hashlib.sha256(f"{seed}:{item['id']}".encode("utf-8")).hexdigest()
        return digest, str(item["id"])

    category = balanced_select(
        records,
        category_budget,
        key=lambda item: (item["domain"], item.get("classification", "Unknown")),
        sort_key=sampled_order,
    )
    semantic = balanced_select(
        records,
        semantic_budget,
        key=lambda item: (item["domain"], item.get("semantic_cluster", "Unknown")),
        sort_key=sampled_order,
    )

    merged: dict[str, dict[str, Any]] = {}
    for view_name, view in (("category", category), ("semantic", semantic)):
        for record in view:
            identifier = str(record["id"])
            if identifier not in merged:
                merged[identifier] = deepcopy(record)
                merged[identifier]["coverage_views"] = []
            merged[identifier]["coverage_views"].append(view_name)

    union = sorted(
        merged.values(),
        key=lambda item: (
            -len(item["coverage_views"]),
            str(item["id"]),
        ),
    )
    return category, semantic, union


def select_final_budget(
    records: list[dict[str, Any]], config: Mapping[str, Any]
) -> list[dict[str, Any]]:
    domain_budgets = config.get("domain_budgets")
    strata = tuple(config.get("ranking_strata", ["domain", "classification"]))

    def stratum(record: dict[str, Any]) -> tuple[Any, ...]:
        return tuple(record.get(field, "Unknown") for field in strata)

    if domain_budgets is not None:
        selected: list[dict[str, Any]] = []
        for domain, budget_value in sorted(domain_budgets.items()):
            domain_records = [record for record in records if record["domain"] == domain]
            budget = int(budget_value)
            if len(domain_records) < budget:
                raise ValueError(
                    f"Domain {domain!r} has {len(domain_records)} candidates but budget is {budget}"
                )
            selected.extend(balanced_select(domain_records, budget, stratum))
        return sorted(selected, key=lambda item: str(item["id"]))

    budget = int(config.get("final_budget", len(records)))
    return balanced_select(records, budget, stratum)
