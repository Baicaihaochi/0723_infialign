from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

from .errors import ConfigurationError, OptionalDependencyError
from .io import save_json


def _records_fingerprint(records: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for record in records:
        for value in (record["id"], record["problem"]):
            encoded = str(value).encode("utf-8", errors="surrogatepass")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
    return digest.hexdigest()


def _encode_embeddings_to_disk(
    records: list[dict[str, Any]],
    model: Any,
    path: Path,
    config: Mapping[str, Any],
    np: Any,
    faiss: Any,
) -> Any:
    batch_size = int(config.get("batch_size", 256))
    chunk_size = max(batch_size, int(config.get("encoding_chunk_size", 4096)))
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary_path = Path(temporary_name)
    os.close(descriptor)
    temporary_path.unlink(missing_ok=True)
    try:
        embedding_map = None
        dimension = None
        for start in range(0, len(records), chunk_size):
            stop = min(start + chunk_size, len(records))
            chunk = model.encode(
                [str(record["problem"]) for record in records[start:stop]],
                batch_size=batch_size,
                show_progress_bar=bool(config.get("show_progress", True)),
                convert_to_numpy=True,
            ).astype("float32")
            if chunk.ndim != 2 or chunk.shape[0] != stop - start:
                raise ValueError("Semantic encoder returned an invalid embedding matrix")
            if not np.isfinite(chunk).all():
                raise ValueError("Semantic encoder returned non-finite values")
            if dimension is None:
                dimension = int(chunk.shape[1])
                embedding_map = np.lib.format.open_memmap(
                    temporary_path,
                    mode="w+",
                    dtype="float32",
                    shape=(len(records), dimension),
                )
            elif chunk.shape[1] != dimension:
                raise ValueError("Semantic encoder changed embedding dimension between chunks")
            faiss.normalize_L2(chunk)
            assert embedding_map is not None
            embedding_map[start:stop] = chunk
        assert embedding_map is not None
        embedding_map.flush()
        del embedding_map
        with temporary_path.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return np.load(path, mmap_mode="r")


def ensure_semantic_clusters(
    records: list[dict[str, Any]], config: Mapping[str, Any], work_dir: Path
) -> int:
    if not records:
        return 0
    if records and all("semantic_cluster" in record for record in records):
        return len({str(record["semantic_cluster"]) for record in records})
    if not bool(config.get("enabled", False)):
        raise ConfigurationError(
            "Semantic clusters are missing. Enable semantic clustering or provide semantic_cluster."
        )

    try:
        import faiss
        import numpy as np
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise OptionalDependencyError(
            "Semantic clustering requires the 'semantic' optional dependency"
        ) from error

    model_name = str(
        config.get("model", "Alibaba-NLP/gte-base-en-v1.5")
    ).strip()
    work_dir.mkdir(parents=True, exist_ok=True)
    embedding_path = work_dir / "question_embeddings.npy"
    metadata_path = work_dir / "question_embeddings.meta.json"
    fingerprint = _records_fingerprint(records)
    expected_metadata = {
        "format_version": "1.0",
        "model": model_name,
        "model_revision": config.get("model_revision"),
        "record_count": len(records),
        "records_sha256": fingerprint,
        "l2_normalized": True,
    }
    embeddings = None
    can_reuse = (
        bool(config.get("reuse_embeddings", True))
        and embedding_path.is_file()
        and metadata_path.is_file()
    )
    if can_reuse:
        try:
            cached_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            cached_metadata = None
        if cached_metadata == expected_metadata:
            cached = np.load(embedding_path, mmap_mode="r")
            if cached.ndim == 2 and cached.shape[0] == len(records) and cached.dtype == np.float32:
                embeddings = cached

    if embeddings is None:
        model_kwargs: dict[str, Any] = {
            "trust_remote_code": bool(config.get("trust_remote_code", True))
        }
        if config.get("model_revision"):
            model_kwargs["revision"] = str(config["model_revision"])
        model = SentenceTransformer(model_name, **model_kwargs)
        embeddings = _encode_embeddings_to_disk(
            records, model, embedding_path, config, np, faiss
        )
        save_json(expected_metadata, metadata_path)

    initial_k = min(int(config.get("initial_k", 100)), len(records))
    if initial_k < 1:
        raise ConfigurationError("semantic.initial_k must be positive")
    target = int(config.get("selection_budget", len(records)))
    niter = int(config.get("niter", 30))
    seed = int(config.get("seed", 42))
    use_gpu = bool(config.get("use_gpu", True)) and faiss.get_num_gpus() > 0

    k = initial_k
    while True:
        kmeans = faiss.Kmeans(
            embeddings.shape[1],
            k,
            niter=niter,
            verbose=bool(config.get("verbose", False)),
            gpu=use_gpu,
            seed=seed,
        )
        kmeans.train(embeddings)
        _, labels = kmeans.assign(embeddings)
        counts = np.bincount(labels.reshape(-1), minlength=k)
        average_quota = target / k
        small_count = int(np.sum(counts < average_quota))
        if small_count == 0 or k == 1:
            break
        new_k = max(1, k - small_count)
        if new_k == k:
            break
        k = new_k

    for record, label in zip(records, labels.reshape(-1).tolist(), strict=True):
        record["semantic_cluster"] = int(label)
    return k
