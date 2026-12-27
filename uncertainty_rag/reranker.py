"""Config-aligned cross-encoder reranker (Apache-2.0 MS-MARCO MiniLM) with SQLite score caching."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from uncertainty_rag.cache import SQLiteCache, make_key
from uncertainty_rag.config import get_device


class CrossEncoderReranker:
    """Lazy-loaded cross-encoder reranker honoring ExperimentConfig.rerank_model."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        offline: bool = True,
        batch_size: int = 32,
        cache: Optional[SQLiteCache] = None,
    ):
        self.model_name = model_name
        self.offline = offline
        self.batch_size = batch_size
        self.cache = cache
        self._model = None
        self._calibrated_pair_ms: Optional[float] = None
        self.last_compute_latency_ms: float = 0.0

    def _load(self):
        if self._model is not None:
            return self._model
        if self.offline:
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["HF_HUB_OFFLINE"] = "1"
        from sentence_transformers import CrossEncoder

        load_target = self.model_name
        if self.offline:
            try:
                from huggingface_hub import snapshot_download

                load_target = snapshot_download(self.model_name, local_files_only=True)
            except Exception:
                load_target = self.model_name

        device = get_device()
        self._model = CrossEncoder(
            load_target,
            device=device,
        )
        return self._model

    def _calibrate_pair_latency(self, query: str, docs: List[str]) -> float:
        if self._calibrated_pair_ms is not None:
            return self._calibrated_pair_ms
        probe = docs[: min(6, len(docs))]
        if not probe:
            return 0.0
        model = self._load()
        pairs = [(query, d) for d in probe]
        t0 = time.perf_counter()
        _ = model.predict(pairs, batch_size=len(pairs), show_progress_bar=False)
        self._calibrated_pair_ms = (time.perf_counter() - t0) * 1000.0 / max(len(probe), 1)
        return self._calibrated_pair_ms

    def score(self, query: str, docs: List[str]) -> np.ndarray:
        """Return raw cross-encoder logits for each (query, doc) pair (cached in SQLite)."""
        if not docs:
            self.last_compute_latency_ms = 0.0
            return np.zeros((0,), dtype=np.float32)

        ns = f"rerank:{self.model_name}"
        out = np.zeros(len(docs), dtype=np.float32)
        pair_lat = np.full(len(docs), np.nan, dtype=np.float64)
        missing_docs: List[str] = []
        missing_keys: List[str] = []
        seen_keys: Dict[str, List[int]] = {}

        for i, d in enumerate(docs):
            key = make_key("rr_v1", self.model_name, query, d)
            if self.cache is not None:
                hit = self.cache.get_json(ns, key)
                if hit is not None:
                    if isinstance(hit, dict) and "score" in hit:
                        out[i] = float(hit["score"])
                        lat = hit.get("latency_ms", None)
                        if lat is not None and float(lat) > 0.0:
                            pair_lat[i] = float(lat)
                    else:
                        out[i] = float(hit)
                    continue
            if key in seen_keys:
                seen_keys[key].append(i)
            else:
                seen_keys[key] = [i]
                missing_docs.append(d)
                missing_keys.append(key)

        fresh_ms: Optional[float] = None
        if missing_docs:
            model = self._load()
            pairs = [(query, d) for d in missing_docs]
            t0 = time.perf_counter()
            scores = np.asarray(
                model.predict(
                    pairs,
                    batch_size=self.batch_size,
                    show_progress_bar=False,
                ),
                dtype=np.float32,
            )
            fresh_ms = (time.perf_counter() - t0) * 1000.0 / max(len(pairs), 1)
            self._calibrated_pair_ms = fresh_ms
            to_cache: List[Tuple[str, Any]] = []
            for key, s in zip(missing_keys, scores):
                val = float(s)
                to_cache.append((key, {"score": val, "latency_ms": float(fresh_ms)}))
                for orig_i in seen_keys[key]:
                    out[orig_i] = val
                    pair_lat[orig_i] = float(fresh_ms)
            if self.cache is not None and to_cache:
                self.cache.set_json_many(ns, to_cache)

        if np.isnan(pair_lat).any():
            fill_ms = fresh_ms if fresh_ms is not None else self._calibrate_pair_latency(query, docs)
            pair_lat = np.where(np.isnan(pair_lat), fill_ms, pair_lat)

        self.last_compute_latency_ms = float(np.sum(pair_lat))
        return out

    def rerank(
        self,
        query: str,
        docs: List[str],
        topk: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (order_indices, sorted_scores) for topk docs."""
        scores = self.score(query, docs)
        if len(scores) == 0:
            return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.float32)
        order = np.argsort(-scores)
        if topk is not None:
            order = order[:topk]
        return order.astype(np.int64), scores[order].astype(np.float32)
