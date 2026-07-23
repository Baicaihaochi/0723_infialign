from __future__ import annotations

import unittest

from infialign.schema import canonicalize_record, stable_example_id


class SchemaTest(unittest.TestCase):
    def test_null_identifier_is_replaced_by_stable_identifier(self) -> None:
        source = {
            "name": "source-a",
            "domain": "math",
            "fields": {"id": "sample_id", "problem": "question", "response": "answer"},
        }
        record = {"sample_id": None, "question": "What is 1+1?", "answer": "2"}

        canonical = canonicalize_record(record, source)

        self.assertEqual(
            canonical["id"],
            stable_example_id("source-a", "What is 1+1?", "2"),
        )
        self.assertEqual(canonical["validator_route"], "format")

    def test_explicit_identifier_is_namespaced_and_preserved(self) -> None:
        source = {
            "name": "source-a",
            "domain": "general",
            "fields": {"id": "id", "problem": "problem", "response": "response"},
        }
        canonical = canonicalize_record(
            {"id": "17", "problem": "Question", "response": "Answer"}, source
        )
        self.assertEqual(canonical["id"], "source-a:17")
        self.assertEqual(canonical["metadata"]["original_id"], "17")

    def test_source_and_domain_can_come_from_record_fields(self) -> None:
        source = {
            "name": "mixed",
            "source_field": "origin",
            "domain_field": "task.domain",
            "fields": {"problem": "question", "response": "answer"},
        }
        record = {
            "origin": "source-b",
            "task": {"domain": "code"},
            "question": "Reverse an array.",
            "answer": "Use two pointers.",
        }

        canonical = canonicalize_record(record, source)

        self.assertEqual(canonical["source_id"], "source-b")
        self.assertEqual(canonical["domain"], "code")
        self.assertEqual(canonical["validator_route"], "code")


if __name__ == "__main__":
    unittest.main()
