from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

from .audit import PipelineAuditAccumulator
from .classification import ensure_classifications
from .configuration import validate_pipeline_config
from .curriculum import build_curriculum
from .dedup import deduplicate_union
from .decontamination import decontaminate
from .errors import ConfigurationError
from .filters import filter_records
from .io import iter_records, load_config, resolve_path, save_json, save_records
from .llm import complete_missing_responses
from .lengths import annotate_response_token_lengths
from .provenance import new_run_manifest, save_manifest, source_artifact, utc_now
from .schema import canonicalize_record, validate_canonical_record
from .selection import build_coverage_candidates, select_final_budget
from .semantic import ensure_semantic_clusters
from .validation import validate_and_repair


def _resolved_decontamination_config(
    config: Mapping[str, Any], base_dir: Path
) -> dict[str, Any]:
    resolved = deepcopy(dict(config))
    benchmarks = []
    for raw_spec in resolved.get("benchmarks", []):
        spec = dict(raw_spec)
        spec["path"] = str(resolve_path(spec["path"], base_dir))
        if spec.get("embedding_path"):
            spec["embedding_path"] = str(resolve_path(spec["embedding_path"], base_dir))
        benchmarks.append(spec)
    resolved["benchmarks"] = benchmarks
    return resolved


class CurationPipeline:
    def __init__(
        self,
        config: Mapping[str, Any],
        base_dir: Path,
        *,
        config_path: str | None = None,
    ) -> None:
        self.config = deepcopy(dict(config))
        validate_pipeline_config(self.config)
        self.base_dir = base_dir
        self.config_path = config_path
        output_config = self.config.get("output", {})
        self.output_dir = resolve_path(output_config.get("directory", "outputs/run"), base_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.output_dir / "run_manifest.json"
        self.manifest = new_run_manifest(self.config, config_path=config_path)
        self.audit_accumulator = PipelineAuditAccumulator()

    @classmethod
    def from_file(cls, path: str | Path) -> "CurationPipeline":
        config, base_dir = load_config(path)
        return cls(config, base_dir, config_path=str(Path(path).resolve()))

    def _stage_path(self, name: str) -> Path:
        return self.output_dir / f"{name}.jsonl"

    def _save_stage(self, name: str, records: list[dict[str, Any]]) -> None:
        artifact = save_records(records, self._stage_path(name))
        artifact["path"] = self._relative_output_path(artifact["path"])
        self.manifest["stages"][name] = artifact
        self.audit_accumulator.add_stage(name, records)
        save_manifest(self.manifest, self.manifest_path)

    def _relative_output_path(self, value: str) -> str:
        path = Path(value)
        try:
            return str(path.resolve().relative_to(self.output_dir.resolve()))
        except ValueError:
            return str(path)

    def _save_json_artifact(self, name: str, value: Any, path: Path) -> None:
        artifact = save_json(value, path)
        artifact["path"] = self._relative_output_path(artifact["path"])
        self.manifest["artifacts"][name] = artifact
        save_manifest(self.manifest, self.manifest_path)

    def _save_records_artifact(
        self, name: str, records: list[dict[str, Any]], path: Path
    ) -> None:
        artifact = save_records(records, path)
        artifact["path"] = self._relative_output_path(artifact["path"])
        self.manifest["artifacts"][name] = artifact
        save_manifest(self.manifest, self.manifest_path)

    def _prepare_manifest_sources(self) -> None:
        hash_inputs = bool(self.config.get("output", {}).get("hash_inputs", True))
        resolved_sources = []
        for source in self.config["sources"]:
            path = resolve_path(source["path"], self.base_dir)
            if not path.is_file():
                raise FileNotFoundError(f"Data file does not exist: {path}")
            resolved_sources.append(source_artifact(source, path, hash_file=hash_inputs))
        self.manifest["sources"] = resolved_sources
        save_manifest(self.manifest, self.manifest_path)

    def normalize_sources(self) -> list[dict[str, Any]]:
        sources = self.config.get("sources")
        if not isinstance(sources, list) or not sources:
            raise ConfigurationError("sources must be a non-empty array")
        normalized: list[dict[str, Any]] = []
        identifier_counts: dict[str, int] = {}
        seen_identifiers: set[str] = set()
        for source_index, source in enumerate(sources):
            path = resolve_path(source["path"], self.base_dir)
            source_count = 0
            for record in iter_records(path):
                canonical = canonicalize_record(record, source)
                validate_canonical_record(canonical)
                base_identifier = str(canonical["id"])
                collision_index = identifier_counts.get(base_identifier, 0)
                candidate_identifier = base_identifier
                while candidate_identifier in seen_identifiers:
                    collision_index += 1
                    candidate_identifier = f"{base_identifier}-duplicate-{collision_index}"
                identifier_counts[base_identifier] = collision_index
                if candidate_identifier != base_identifier:
                    canonical.setdefault("metadata", {})["canonical_id_collision_index"] = (
                        collision_index
                    )
                    canonical["id"] = candidate_identifier
                seen_identifiers.add(candidate_identifier)
                normalized.append(canonical)
                source_count += 1
            self.manifest["sources"][source_index]["records"] = source_count
        return normalized

    def run(self) -> dict[str, Any]:
        self.manifest = new_run_manifest(self.config, config_path=self.config_path)
        self.audit_accumulator = PipelineAuditAccumulator()
        try:
            self._prepare_manifest_sources()
            audit = self._run_impl()
        except Exception as error:
            self.manifest["status"] = "failed"
            self.manifest["completed_at_utc"] = utc_now()
            self.manifest["failure"] = {
                "type": type(error).__name__,
                "message": str(error),
            }
            save_manifest(self.manifest, self.manifest_path)
            raise
        self.manifest["status"] = "complete"
        self.manifest["completed_at_utc"] = utc_now()
        save_manifest(self.manifest, self.manifest_path)
        return audit

    def _run_impl(self) -> dict[str, Any]:

        normalized = self.normalize_sources()
        self._save_stage("00_normalized", normalized)

        filter_config = dict(self.config.get("filters", {}))
        completion_config = dict(self.config.get("completion", {}))
        if bool(completion_config.get("enabled", False)):
            filter_config["allow_missing_response"] = True
        filtered, filter_rejections = filter_records(normalized, filter_config)
        del normalized

        missing_after_completion = complete_missing_responses(filtered, completion_config)
        if missing_after_completion:
            missing_set = set(missing_after_completion)
            filtered = [record for record in filtered if str(record["id"]) not in missing_set]
            filter_rejections.extend(
                {"id": identifier, "reason": "missing_response_after_completion"}
                for identifier in missing_after_completion
            )
        self._save_json_artifact(
            "filter_rejections",
            filter_rejections,
            self.output_dir / "00_filter_rejections.json",
        )
        self._save_stage("01_filtered", filtered)

        length_config = dict(self.config.get("length", {}))
        annotate_response_token_lengths(filtered, length_config)

        ensure_classifications(filtered, self.config.get("classification", {}))
        semantic_config = dict(self.config.get("semantic", {}))
        selection_config = dict(self.config.get("selection", {}))
        semantic_config.setdefault(
            "selection_budget", int(selection_config.get("semantic_budget", len(filtered)))
        )
        final_cluster_count = ensure_semantic_clusters(
            filtered, semantic_config, self.output_dir / "semantic"
        )
        self._save_stage("02_annotated", filtered)

        category_budget = int(selection_config.get("category_budget", len(filtered)))
        semantic_budget = int(selection_config.get("semantic_budget", len(filtered)))
        category, semantic, union = build_coverage_candidates(
            filtered,
            category_budget,
            semantic_budget,
            int(selection_config.get("seed", 42)),
        )
        self._save_stage("03_category_candidates", category)
        self._save_stage("04_semantic_candidates", semantic)
        self._save_stage("05_candidate_union", union)
        del category, semantic, filtered

        dedup_config = self.config.get("deduplication", {})
        references = ()
        if dedup_config.get("reference_path"):
            references = iter_records(
                resolve_path(dedup_config["reference_path"], self.base_dir)
            )
        deduplicated, duplicate_records = deduplicate_union(
            union,
            int(dedup_config.get("ngram_size", 20)),
            references,
            index_backend=str(dedup_config.get("index_backend", "memory")),
            index_work_dir=self.output_dir,
        )
        del union
        self._save_stage("06_deduplicated", deduplicated)
        self._save_json_artifact(
            "duplicate_records",
            duplicate_records,
            self.output_dir / "06_duplicate_records.json",
        )

        ranked = select_final_budget(deduplicated, selection_config)
        ranked_count = len(ranked)
        del deduplicated
        self._save_stage("07_ranked", ranked)

        verified, validation_records = validate_and_repair(
            ranked, self.config.get("validation", {})
        )
        if any(int(entry.get("regenerations", 0)) > 0 for entry in validation_records):
            annotate_response_token_lengths(verified, length_config, force=True)
        verified_count = len(verified)
        self._save_stage("08_verified", verified)
        del ranked
        self._save_json_artifact(
            "validation_records",
            validation_records,
            self.output_dir / "08_validation_records.json",
        )

        decontamination_config = _resolved_decontamination_config(
            self.config.get("decontamination", {"enabled": False}), self.base_dir
        )
        decontamination_config["_work_dir"] = str(self.output_dir)
        final, contamination_records, contamination_stats = decontaminate(
            verified, decontamination_config
        )
        self._save_stage("09_decontaminated", final)
        del verified
        self._save_json_artifact(
            "contamination_records",
            contamination_records,
            self.output_dir / "09_contamination_records.json",
        )

        phase1, full = build_curriculum(final, self.config.get("curriculum", {}))
        self._save_records_artifact(
            "sft_phase1", phase1, self.output_dir / "sft_phase1.jsonl"
        )
        self._save_records_artifact("sft_full", full, self.output_dir / "sft_full.jsonl")

        dataset_name = str(
            self.config.get("output", {}).get("dataset_name", "InfiAlign-SFT")
        )
        final_path = self.output_dir / f"{dataset_name}.jsonl"
        self._save_records_artifact("final_dataset", final, final_path)

        audit = self.audit_accumulator.build(
            filter_rejections=filter_rejections,
            duplicate_records=duplicate_records,
            validation_records=validation_records,
            contamination_records=contamination_records,
            contamination_stats=contamination_stats,
            final_cluster_count=final_cluster_count,
        )
        audit["curriculum"] = {
            "phase1_count": len(phase1),
            "full_count": len(full),
            "phase1_is_subset_of_full": {record["id"] for record in phase1}.issubset(
                {record["id"] for record in full}
            ),
        }
        domain_budgets = selection_config.get("domain_budgets")
        requested_budget = (
            sum(int(value) for value in domain_budgets.values())
            if isinstance(domain_budgets, Mapping)
            else int(selection_config["final_budget"])
        )
        audit["output_size_audit"] = {
            "requested_pre_verification_budget": requested_budget,
            "ranked_count": ranked_count,
            "verified_count": verified_count,
            "final_count_after_decontamination": len(final),
            "removed_after_ranking": ranked_count - len(final),
            "replenishment_enabled": False,
        }
        audit["outputs"] = {
            "final_dataset": str(final_path),
            "phase1_dataset": str(self.output_dir / "sft_phase1.jsonl"),
            "full_dataset": str(self.output_dir / "sft_full.jsonl"),
            "run_manifest": str(self.manifest_path),
        }
        self._save_json_artifact("audit", audit, self.output_dir / "audit.json")
        return audit
