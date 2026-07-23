from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from infialign.dedup import deduplicate_union
from infialign.selection import balanced_select, build_coverage_candidates


def _record(identifier: str, group: str, response_words: int = 1) -> dict[str, object]:
    return {
        "id": identifier,
        "problem": f"Unique prompt for {identifier}",
        "response": "word " * response_words,
        "domain": "math",
        "classification": group,
        "semantic_cluster": group,
    }


class SelectionAndDedupTest(unittest.TestCase):
    def test_balanced_selection_round_robins_across_groups(self) -> None:
        records = [
            _record("a-long", "a", 10),
            _record("a-short", "a", 2),
            _record("b-long", "b", 8),
            _record("b-short", "b", 1),
        ]

        selected = balanced_select(records, 2, lambda item: item["classification"])

        self.assertEqual({item["id"] for item in selected}, {"a-long", "b-long"})

    def test_union_records_both_coverage_views(self) -> None:
        records = [_record("one", "a"), _record("two", "b")]

        _, _, union = build_coverage_candidates(records, 2, 2)

        self.assertTrue(all(item["coverage_views"] == ["category", "semantic"] for item in union))

    def test_global_dedup_keeps_higher_priority_record(self) -> None:
        common_problem = "one two three four five six seven eight nine ten"
        higher_priority = {
            **_record("preferred", "a", 2),
            "problem": common_problem,
            "coverage_views": ["category", "semantic"],
        }
        lower_priority = {
            **_record("rejected", "b", 20),
            "problem": common_problem,
            "coverage_views": ["category"],
        }

        clean, duplicates = deduplicate_union(
            [lower_priority, higher_priority], ngram_size=5
        )

        self.assertEqual([item["id"] for item in clean], ["preferred"])
        self.assertEqual(duplicates[0]["matched_id"], "preferred")

    def test_disk_backed_exact_dedup_matches_memory_backend(self) -> None:
        problem = "one two three four five six seven eight nine ten"
        records = [
            {**_record("first", "a", 3), "problem": problem},
            {**_record("second", "b", 2), "problem": problem},
        ]
        memory_result = deduplicate_union(records, ngram_size=5)
        with tempfile.TemporaryDirectory() as temporary_directory:
            sqlite_result = deduplicate_union(
                records,
                ngram_size=5,
                index_backend="sqlite",
                index_work_dir=Path(temporary_directory),
            )

        self.assertEqual(
            [item["id"] for item in sqlite_result[0]],
            [item["id"] for item in memory_result[0]],
        )
        self.assertEqual(sqlite_result[1], memory_result[1])


if __name__ == "__main__":
    unittest.main()
