from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


class NGramIndex:
    """Exact first-owner n-gram index with memory and disk-backed implementations."""

    def __init__(
        self,
        backend: str = "memory",
        *,
        work_dir: str | Path | None = None,
        name: str = "ngrams",
    ) -> None:
        if backend not in {"memory", "sqlite"}:
            raise ValueError("N-gram index backend must be memory or sqlite")
        self.backend = backend
        self._memory: dict[str, dict[str, Any]] = {}
        self._connection: sqlite3.Connection | None = None
        self.path: Path | None = None
        if backend == "sqlite":
            directory = Path(work_dir) if work_dir is not None else Path(tempfile.gettempdir())
            directory.mkdir(parents=True, exist_ok=True)
            descriptor, temporary_name = tempfile.mkstemp(
                dir=directory, prefix=f".{name}.", suffix=".sqlite"
            )
            # sqlite creates the database itself; close the reservation descriptor first.
            os.close(descriptor)
            Path(temporary_name).unlink(missing_ok=True)
            self.path = Path(temporary_name)
            self._connection = sqlite3.connect(str(self.path))
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA synchronous=NORMAL")
            self._connection.execute(
                "CREATE TABLE ngrams (ngram TEXT PRIMARY KEY, payload TEXT NOT NULL) WITHOUT ROWID"
            )

    def add_many(
        self, ngrams: Iterable[str], payload: Mapping[str, Any]
    ) -> None:
        frozen = dict(payload)
        if self.backend == "memory":
            for ngram in ngrams:
                self._memory.setdefault(ngram, frozen)
            return
        assert self._connection is not None
        serialized = json.dumps(frozen, ensure_ascii=False, sort_keys=True)
        self._connection.executemany(
            "INSERT OR IGNORE INTO ngrams (ngram, payload) VALUES (?, ?)",
            ((ngram, serialized) for ngram in ngrams),
        )

    def find_first(
        self, ngrams: Sequence[str]
    ) -> tuple[str, dict[str, Any]] | None:
        if self.backend == "memory":
            for ngram in ngrams:
                if ngram in self._memory:
                    return ngram, self._memory[ngram]
            return None
        assert self._connection is not None
        # Stay below conservative SQLite variable limits while preserving n-gram order.
        for start in range(0, len(ngrams), 500):
            chunk = ngrams[start : start + 500]
            if not chunk:
                continue
            placeholders = ",".join("?" for _ in chunk)
            rows = self._connection.execute(
                f"SELECT ngram, payload FROM ngrams WHERE ngram IN ({placeholders})",
                tuple(chunk),
            )
            matches = {ngram: json.loads(payload) for ngram, payload in rows}
            for ngram in chunk:
                if ngram in matches:
                    return ngram, matches[ngram]
        return None

    def close(self) -> None:
        if self._connection is not None:
            self._connection.commit()
            self._connection.close()
            self._connection = None
        if self.path is not None:
            for suffix in ("", "-wal", "-shm"):
                Path(str(self.path) + suffix).unlink(missing_ok=True)

    def __enter__(self) -> "NGramIndex":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
