from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from infialign.io import load_records
from infialign.pipeline import CurationPipeline


class PipelineTest(unittest.TestCase):
    def test_end_to_end_pipeline_writes_auditable_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            candidates = root / "candidates.jsonl"
            benchmark = root / "benchmark.jsonl"
            raw_records = [
                {
                    "id": f"item-{index}",
                    "domain": domain,
                    "problem": problem,
                    "response": response,
                    "classification": classification,
                    "difficulty": difficulty,
                    "semantic_cluster": index,
                    "validator_route": "format",
                }
                for index, (domain, problem, response, classification, difficulty) in enumerate(
                    [
                        ("math", "Solve the first unique arithmetic task.", "The answer is two.", "Algebra", "easy"),
                        ("code", "Describe the second unique array task.", "Use a linear scan.", "Array", "easy"),
                        ("science", "Explain the third unique physics task.", "Inertia explains it.", "Physics (general)", "medium"),
                        ("general", "This held out benchmark sentence is copied exactly.", "It is a copied item.", "Logic and Reasoning", "medium"),
                    ]
                )
            ]
            candidates.write_text(
                "".join(json.dumps(record) + "\n" for record in raw_records),
                encoding="utf-8",
            )
            benchmark.write_text(
                json.dumps({"problem": "This held out benchmark sentence is copied exactly."}) + "\n",
                encoding="utf-8",
            )
            config = {
                "sources": [
                    {
                        "name": "test-source",
                        "path": str(candidates),
                        "domain_field": "domain",
                        "fields": {
                            "id": "id",
                            "problem": "problem",
                            "response": "response",
                            "classification": "classification",
                            "difficulty": "difficulty",
                            "semantic_cluster": "semantic_cluster",
                            "validator_route": "validator_route",
                        },
                    }
                ],
                "classification": {"enabled": False, "fail_on_unknown": True},
                "length": {"mode": "whitespace"},
                "semantic": {"enabled": False},
                "selection": {
                    "category_budget": 4,
                    "semantic_budget": 4,
                    "final_budget": 4,
                },
                "deduplication": {"ngram_size": 20},
                "validation": {
                    "enabled": True,
                    "fallback_route": "format",
                    "routes": {"format": {"type": "format"}},
                },
                "decontamination": {
                    "enabled": True,
                    "ngram_size": 5,
                    "benchmarks": [{"name": "held-out", "path": str(benchmark)}],
                    "semantic": {"enabled": False},
                },
                "curriculum": {
                    "enabled": True,
                    "phase1_fraction": 0.7,
                    "require_difficulty": True,
                },
                "output": {
                    "directory": str(root / "outputs"),
                    "dataset_name": "final",
                },
            }

            audit = CurationPipeline(config, root).run()

            self.assertEqual(audit["stage_counts"]["00_normalized"], 4)
            self.assertEqual(audit["stage_counts"]["09_decontaminated"], 3)
            self.assertEqual(audit["decontamination"]["unique_contaminated_examples"], 1)
            self.assertTrue(audit["curriculum"]["phase1_is_subset_of_full"])
            self.assertEqual(len(load_records(root / "outputs" / "final.jsonl")), 3)
            self.assertTrue((root / "outputs" / "audit.json").is_file())
            manifest = json.loads(
                (root / "outputs" / "run_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["sources"][0]["records"], 4)
            self.assertEqual(len(manifest["sources"][0]["sha256"]), 64)
            self.assertEqual(manifest["stages"]["09_decontaminated"]["records"], 3)
            self.assertEqual(len(manifest["stages"]["09_decontaminated"]["sha256"]), 64)
            contamination = json.loads(
                (root / "outputs" / "09_contamination_records.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertNotIn("matched_text", contamination[0])
            self.assertIn("benchmark_text_sha256", contamination[0])


if __name__ == "__main__":
    unittest.main()
