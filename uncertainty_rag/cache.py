"""Thread-safe SQLite key-value cache replacing O(n^2) JSON rewriting and pickle sprawl."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def make_key(*parts: Any) -> str:
    """Deterministic SHA-256 hex digest over structured cache key parts."""
    payload = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class SQLiteCache:
    """Persistent atomic SQLite cache with WAL mode and typed namespaces.

    Namespaces:
      - `embeddings`: float32 numpy arrays stored as raw BLOB + shape metadata
      - `generation`, `nli`, `minicheck`, `generic`: JSON-serialized dicts/scalars
    """

    def __init__(self, db_path: str = "cache/dc_uaba_cache.sqlite"):
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        os.makedirs(parent, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, timeout=30.0)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kv_cache (
                    namespace TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    PRIMARY KEY (namespace, key)
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vec_cache (
                    namespace TEXT NOT NULL,
                    key TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    blob BLOB NOT NULL,
                    PRIMARY KEY (namespace, key)
                )
                """
            )
            self._conn.commit()
        self._mem_vec: Dict[Tuple[str, str], np.ndarray] = {}
        self._mem_kv: Dict[Tuple[str, str], Any] = {}

    def get_json(self, namespace: str, key: str) -> Optional[Any]:
        mk = (namespace, key)
        if mk in self._mem_kv:
            return self._mem_kv[mk]
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM kv_cache WHERE namespace=? AND key=?",
                (namespace, key),
            ).fetchone()
        if row is None:
            return None
        val = json.loads(row[0])
        self._mem_kv[mk] = val
        return val

    def set_json(self, namespace: str, key: str, value: Any) -> None:
        self._mem_kv[(namespace, key)] = value
        encoded = json.dumps(value, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO kv_cache (namespace, key, value) VALUES (?, ?, ?)",
                (namespace, key, encoded),
            )
            self._conn.commit()

    def set_json_many(self, namespace: str, items: List[Tuple[str, Any]]) -> None:
        if not items:
            return
        rows = []
        for k, v in items:
            self._mem_kv[(namespace, k)] = v
            rows.append((namespace, k, json.dumps(v, ensure_ascii=False)))
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO kv_cache (namespace, key, value) VALUES (?, ?, ?)",
                rows,
            )
            self._conn.commit()

    def get_vector(self, namespace: str, key: str) -> Optional[np.ndarray]:
        mk = (namespace, key)
        if mk in self._mem_vec:
            return self._mem_vec[mk]
        with self._lock:
            row = self._conn.execute(
                "SELECT dim, blob FROM vec_cache WHERE namespace=? AND key=?",
                (namespace, key),
            ).fetchone()
        if row is None:
            return None
        dim, blob = row
        arr = np.frombuffer(blob, dtype=np.float32, count=dim).copy()
        self._mem_vec[mk] = arr
        return arr

    def get_or_compute_embeddings(
        self,
        model_name: str,
        texts: List[str],
        embed_fn,
    ) -> np.ndarray:
        """Return float32 matrix (len(texts), dim) using memory + SQLite cache."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        ns = f"emb:{model_name}"
        keys = [make_key(model_name, t) for t in texts]
        results: List[Optional[np.ndarray]] = [None] * len(texts)
        missing_texts: List[str] = []
        missing_positions: List[int] = []
        missing_keys: List[str] = []

        # Deduplicate misses within the same batch
        seen_missing: Dict[str, int] = {}
        dup_links: List[Tuple[int, str]] = []

        for i, (t, k) in enumerate(zip(texts, keys)):
            vec = self.get_vector(ns, k)
            if vec is not None:
                results[i] = vec
            elif k in seen_missing:
                dup_links.append((i, k))
            else:
                seen_missing[k] = len(missing_texts)
                missing_texts.append(t)
                missing_positions.append(i)
                missing_keys.append(k)

        if missing_texts:
            computed = np.asarray(embed_fn(missing_texts), dtype=np.float32)
            db_rows = []
            for pos, k, vec in zip(missing_positions, missing_keys, computed):
                vec = np.ascontiguousarray(vec, dtype=np.float32)
                results[pos] = vec
                self._mem_vec[(ns, k)] = vec
                db_rows.append((ns, k, int(vec.shape[0]), vec.tobytes()))
            with self._lock:
                self._conn.executemany(
                    "INSERT OR REPLACE INTO vec_cache (namespace, key, dim, blob) VALUES (?, ?, ?, ?)",
                    db_rows,
                )
                self._conn.commit()

            for i, k in dup_links:
                results[i] = self._mem_vec[(ns, k)]

        return np.vstack(results).astype(np.float32)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            n_kv = self._conn.execute("SELECT COUNT(*) FROM kv_cache").fetchone()[0]
            n_vec = self._conn.execute("SELECT COUNT(*) FROM vec_cache").fetchone()[0]
        return {
            "kv_entries": int(n_kv),
            "vec_entries": int(n_vec),
            "mem_kv": len(self._mem_kv),
            "mem_vec": len(self._mem_vec),
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
