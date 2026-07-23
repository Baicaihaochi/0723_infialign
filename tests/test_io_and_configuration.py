from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from pathlib import Path

from infialign.configuration import validate_pipeline_config
from infialign.errors import ConfigurationError
from infialign.io import file_sha256, iter_records, save_records


class IoAndConfigurationTest(unittest.TestCase):
    def test_jsonl_gzip_is_streamed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "records.jsonl.gz"
            with gzip.open(path, "wt", encoding="utf-8") as handle:
                handle.write(json.dumps({"id": 1}) + "\n")
                handle.write(json.dumps({"id": 2}) + "\n")

            iterator = iter_records(path)
            self.assertEqual(next(iterator)["id"], 1)
            self.assertEqual(next(iterator)["id"], 2)
            with self.assertRaises(StopIteration):
                next(iterator)

    def test_jsonl_write_returns_content_digest_without_materializing_generator(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "records.jsonl"
            artifact = save_records(({"id": index} for index in range(3)), path)

            self.assertEqual(artifact["records"], 3)
            self.assertEqual(artifact["sha256"], file_sha256(path))

    def test_config_rejects_ambiguous_final_budget(self) -> None:
        config = {
            "sources": [
                {
                    "name": "source",
                    "path": "data.jsonl",
                    "domain": "math",
                    "fields": {"problem": "problem", "response": "response"},
                }
            ],
            "length": {"mode": "whitespace"},
            "classification": {},
            "semantic": {},
            "selection": {
                "category_budget": 1,
                "semantic_budget": 1,
                "final_budget": 1,
                "domain_budgets": {"math": 1},
            },
            "deduplication": {},
            "validation": {},
            "decontamination": {},
            "curriculum": {},
            "output": {"directory": "outputs", "dataset_name": "dataset"},
        }

        with self.assertRaises(ConfigurationError):
            validate_pipeline_config(config)


if __name__ == "__main__":
    unittest.main()
