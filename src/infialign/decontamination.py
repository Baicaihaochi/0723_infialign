from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .dedup import normalize_prompt, word_ngrams
from .errors import OptionalDependencyError
from .io import iter_records
from .ngram_index import NGramIndex
from .schema import get_nested


def _load_benchmark(spec: Mapping[str, Any]) -> tuple[str, list[str]]:
    name = str(spec.get("name", "benchmark"))
    path = Path(str(spec["path"]))
    text_key = str(spec.get("text_key", "problem"))
    texts: list[str] = []
    for index, item in enumerate(iter_records(path)):
        value = get_nested(item, text_key)
        if value is None or not str(value).strip():
            raise ValueError(f"Benchmark {name}: missing {text_key!r} at row {index}")
        texts.append(str(value))
    if not texts:
        raise ValueError(f"Benchmark {name} is empty: {path}")
    return name, texts


def _text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _match_text_fields(text: str, index: int, preview_chars: int) -> dict[str, Any]:
    return {
        "benchmark_record_index": index,
        "benchmark_text_sha256": _text_digest(text),
        "matched_text_preview": text[:preview_chars],
    }


def lexical_decontaminate(
    records: Sequence[dict[str, Any]],
    benchmarks: Sequence[Mapping[str, Any]],
    ngram_size: int = 15,
    *,
    index_backend: str = "memory",
    index_work_dir: str | Path | None = None,
    preview_chars: int = 160,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    clean: list[dict[str, Any]] = []
    matches: list[dict[str, Any]] = []
    with NGramIndex(
        index_backend,
        work_dir=index_work_dir,
        name="decontamination",
    ) as index:
        for spec in benchmarks:
            name, texts = _load_benchmark(spec)
            for benchmark_index, text in enumerate(texts):
                index.add_many(
                    word_ngrams(normalize_prompt(text), ngram_size),
                    {
                        "benchmark": name,
                        **_match_text_fields(text, benchmark_index, preview_chars),
                    },
                )

        for record in records:
            ngrams = word_ngrams(
                normalize_prompt(str(record["problem"])), ngram_size
            )
            match = index.find_first(ngrams)
            if match is None:
                clean.append(record)
                continue
            matches.append(
                {
                    "id": record["id"],
                    "stage": "lexical",
                    "benchmark": match[1]["benchmark"],
                    "matched_ngram": match[0],
                    "benchmark_record_index": match[1]["benchmark_record_index"],
                    "benchmark_text_sha256": match[1]["benchmark_text_sha256"],
                    "matched_text_preview": match[1]["matched_text_preview"],
                }
            )
    return clean, matches


def semantic_decontaminate(
    records: Sequence[dict[str, Any]],
    benchmarks: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not records:
        return [], []
    try:
        import faiss
        import numpy as np
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise OptionalDependencyError(
            "Semantic decontamination requires the 'semantic' optional dependency"
        ) from error

    model = SentenceTransformer(
        str(config.get("model", "Alibaba-NLP/gte-base-en-v1.5")),
        trust_remote_code=bool(config.get("trust_remote_code", True)),
    )
    batch_size = int(config.get("batch_size", 256))
    threshold = float(config.get("similarity_threshold", 0.9))
    preview_chars = int(config.get("match_preview_chars", 160))
    candidate_embeddings = model.encode(
        [str(record["problem"]) for record in records],
        batch_size=batch_size,
        show_progress_bar=bool(config.get("show_progress", True)),
        convert_to_numpy=True,
    ).astype("float32")
    faiss.normalize_L2(candidate_embeddings)

    matched_indices: set[int] = set()
    matches: list[dict[str, Any]] = []
    for spec in benchmarks:
        name, texts = _load_benchmark(spec)
        embedding_path = spec.get("embedding_path")
        if embedding_path:
            benchmark_embeddings = np.load(str(embedding_path)).astype("float32")
            if len(benchmark_embeddings) != len(texts):
                raise ValueError(f"Benchmark {name}: embedding and text counts differ")
        else:
            benchmark_embeddings = model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype("float32")
        faiss.normalize_L2(benchmark_embeddings)
        index = faiss.IndexFlatIP(benchmark_embeddings.shape[1])
        index.add(benchmark_embeddings)
        similarities, neighbors = index.search(candidate_embeddings, 1)
        for record_index, similarity in enumerate(similarities[:, 0].tolist()):
            if similarity <= threshold:
                continue
            matched_indices.add(record_index)
            neighbor_index = int(neighbors[record_index, 0])
            matches.append(
                {
                    "id": records[record_index]["id"],
                    "stage": "semantic",
                    "benchmark": name,
                    "similarity": float(similarity),
                    **_match_text_fields(
                        texts[neighbor_index], neighbor_index, preview_chars
                    ),
                }
            )

    clean = [record for index, record in enumerate(records) if index not in matched_indices]
    return clean, matches


def decontaminate(
    records: list[dict[str, Any]], config: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if not bool(config.get("enabled", True)):
        return records, [], {"enabled": False, "input": len(records), "output": len(records)}
    benchmarks = config.get("benchmarks", [])
    if not isinstance(benchmarks, list) or not benchmarks:
        raise ValueError("decontamination.benchmarks must be a non-empty array")

    lexical_clean, lexical_matches = lexical_decontaminate(
        records,
        benchmarks,
        int(config.get("ngram_size", 15)),
        index_backend=str(config.get("lexical_index_backend", "memory")),
        index_work_dir=config.get("_work_dir"),
        preview_chars=int(config.get("match_preview_chars", 160)),
    )
    semantic_config = config.get("semantic", {})
    semantic_matches: list[dict[str, Any]] = []
    final = lexical_clean
    if bool(semantic_config.get("enabled", True)):
        final, semantic_matches = semantic_decontaminate(
            lexical_clean, benchmarks, semantic_config
        )

    all_matches = lexical_matches + semantic_matches
    unique_contaminated = {str(match["id"]) for match in all_matches}
    by_stage: dict[str, int] = defaultdict(int)
    by_benchmark: dict[str, int] = defaultdict(int)
    for match in all_matches:
        by_stage[str(match["stage"])] += 1
        by_benchmark[str(match["benchmark"])] += 1
    stats = {
        "enabled": True,
        "input": len(records),
        "output": len(final),
        "unique_contaminated_examples": len(unique_contaminated),
        "match_records": len(all_matches),
        "matches_by_stage": dict(sorted(by_stage.items())),
        "matches_by_benchmark": dict(sorted(by_benchmark.items())),
    }
    return final, all_matches, stats
