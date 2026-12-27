"""Provenance-preserving full-passage or chunk retriever with un-compressed entropy, Adaptive-k gaps, & U_ret."""

from __future__ import annotations

import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
from rank_bm25 import BM25Okapi
from scipy.stats import spearmanr

from uncertainty_rag.cache import SQLiteCache
from uncertainty_rag.config import ExperimentConfig, get_device
from uncertainty_rag.reranker import CrossEncoderReranker
from uncertainty_rag.token_util import token_length

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-float(np.clip(x, -40.0, 40.0))))


def _softmax(x: np.ndarray, temp: float = 1.0) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if len(arr) == 0:
        return np.array([], dtype=np.float64)
    scaled = arr / max(float(temp), 1e-6)
    scaled = scaled - np.max(scaled)
    exp_s = np.exp(np.clip(scaled, -40.0, 40.0))
    return exp_s / (np.sum(exp_s) + 1e-12)


def _minmax(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if len(arr) == 0:
        return arr
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-12:
        return np.full_like(arr, 0.5)
    return (arr - lo) / (hi - lo)


def normalized_entropy(probs: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    if len(p) <= 1:
        return 0.0
    p = p / (p.sum() + 1e-12)
    h = -float(np.sum(p * np.log(p + 1e-12)))
    return float(np.clip(h / math.log(len(p)), 0.0, 1.0))


def gini_coefficient(probs: np.ndarray) -> float:
    p = np.sort(np.asarray(probs, dtype=np.float64))
    n = len(p)
    if n <= 1:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    denom = (n - 1) * float(p.sum()) + 1e-12
    return float(np.clip(np.sum((2.0 * idx - n - 1.0) * p) / denom, 0.0, 1.0))


def rank_weighted_entropy(probs: np.ndarray) -> float:
    p = np.sort(np.asarray(probs, dtype=np.float64))[::-1]
    n = len(p)
    if n <= 1:
        return 0.0
    ranks = np.arange(1, n + 1, dtype=np.float64)
    weights = 1.0 / np.log2(ranks + 1.0)
    eps = 1e-12
    w_ent = float(np.sum(weights * (-p * np.log(p + eps))))
    unif = np.full(n, 1.0 / n)
    max_val = float(np.sum(weights * (-unif * np.log(unif + eps))))
    if max_val < 1e-12:
        return 0.0
    return float(np.clip(w_ent / max_val, 0.0, 1.0))


def chunk_passages(
    contexts: List[Dict[str, Any]],
    chunk_size: int = 64,
    stride: int = 16,
    min_chunk_tokens: int = 6,
) -> List[Dict[str, Any]]:
    """Sentence-aware overlapping chunker preserving exact title & supporting provenance."""
    out: List[Dict[str, Any]] = []
    seen = set()
    for ctx in contexts:
        title = str(ctx.get("title", ""))
        text = str(ctx.get("text", "")).strip()
        is_sup = bool(ctx.get("is_supporting", ctx.get("is_gold", False)))
        if not text:
            continue
        sents = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()] or [text]
        buf: List[str] = []
        buf_tok = 0
        for sent in sents:
            st = token_length(sent)
            if buf and buf_tok + st > chunk_size:
                chunk_str = " ".join(buf)
                key = (title, chunk_str)
                if key not in seen and token_length(chunk_str) >= min_chunk_tokens:
                    seen.add(key)
                    out.append({"text": chunk_str, "title": title, "is_supporting": is_sup, "is_gold": is_sup, "tokens": token_length(chunk_str)})
                overlap: List[str] = []
                overlap_tok = 0
                for prev in reversed(buf):
                    pt = token_length(prev)
                    if overlap_tok + pt <= stride:
                        overlap.insert(0, prev)
                        overlap_tok += pt
                    else:
                        break
                buf = overlap
                buf_tok = overlap_tok
            buf.append(sent)
            buf_tok += st
        if buf:
            chunk_str = " ".join(buf)
            key = (title, chunk_str)
            if key not in seen and (token_length(chunk_str) >= min_chunk_tokens or not out):
                seen.add(key)
                out.append({"text": chunk_str, "title": title, "is_supporting": is_sup, "is_gold": is_sup, "tokens": token_length(chunk_str)})
    return out


def full_passages(contexts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Preserve every evidence passage verbatim with title, supporting flag, and exact token count."""
    out: List[Dict[str, Any]] = []
    seen = set()
    for ctx in contexts:
        title = str(ctx.get("title", ""))
        text = str(ctx.get("text", "")).strip()
        is_sup = bool(ctx.get("is_supporting", ctx.get("is_gold", False)))
        if not text:
            continue
        key = (title, text)
        if key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "text": text,
                "title": title,
                "is_supporting": is_sup,
                "is_gold": is_sup,
                "tokens": token_length(text),
            }
        )
    return out


@dataclass
class CandidatePool:
    """Shared candidate pool handed identically to every selector/policy."""

    query: str
    chunks: List[str]
    chunk_is_gold: List[bool]
    chunk_titles: List[str]
    chunk_tokens: List[int]
    query_emb: np.ndarray
    embeddings: np.ndarray
    rerank_scores: np.ndarray
    dense_scores: np.ndarray
    sparse_scores: np.ndarray
    combined_scores: np.ndarray
    ret_features: Dict[str, float]
    retrieval_latency_ms: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.chunks)


class HybridRetriever:
    """Lazy-loading single-pass BM25 + dense + cross-encoder retriever (cached in SQLite)."""

    def __init__(self, config: ExperimentConfig, cache: Optional[SQLiteCache] = None):
        self.config = config
        self.cache = cache
        self._embedder = None
        self._reranker = CrossEncoderReranker(
            model_name=config.rerank_model,
            offline=config.offline,
            cache=cache,
        )

    def _load_embedder(self):
        if self._embedder is not None:
            return self._embedder
        if self.config.offline:
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["HF_HUB_OFFLINE"] = "1"
        from sentence_transformers import SentenceTransformer

        load_target = self.config.embed_model
        if self.config.offline:
            try:
                from huggingface_hub import snapshot_download

                load_target = snapshot_download(self.config.embed_model, local_files_only=True)
            except Exception:
                load_target = self.config.embed_model
        self._embedder = SentenceTransformer(load_target, device=get_device())
        return self._embedder

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        embs = self._load_embedder().encode(
            texts,
            normalize_embeddings=True,
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(embs, dtype=np.float32)

    def cached_embed(self, texts: List[str]) -> np.ndarray:
        if self.cache is not None:
            return self.cache.get_or_compute_embeddings(self.config.embed_model, texts, self.embed_texts)
        return self.embed_texts(texts)

    def _compute_ret_features(
        self,
        query_emb: np.ndarray,
        chunk_embs: np.ndarray,
        rerank_scores: np.ndarray,
        dense_scores: np.ndarray,
        sparse_scores: np.ndarray,
        seed: int = 42,
    ) -> Dict[str, float]:
        n = len(rerank_scores)
        if n == 0:
            return {
                "ret_top1_logit": -10.0,
                "ret_top1_prob": 0.0,
                "ret_top2_prob": 0.0,
                "ret_logit_margin": 0.0,
                "ret_prob_margin": 0.0,
                "ret_z_score": 0.0,
                "ret_rel_conf": 0.5,
                "ret_entropy": 1.0,
                "ret_gini": 0.0,
                "ret_rw_entropy": 1.0,
                "ret_sd_spearman": 0.0,
                "ret_emb_consistency": 0.0,
                "ret_top5_dispersion": 1.0,
                "ret_score_std": 0.0,
                "ret_score_var": 0.0,
                "ret_gap_max": 0.0,
                "ret_gap_idx": 1.0,
                "num_candidates": 0.0,
            }

        order = np.argsort(-rerank_scores)
        r_sorted = rerank_scores[order].astype(np.float64)
        top1_logit = float(r_sorted[0])
        top2_logit = float(r_sorted[1]) if n > 1 else top1_logit - 5.0

        cal_probs = np.array([_sigmoid(float(s) / self.config.logit_temp) for s in r_sorted], dtype=np.float64)
        top1_prob = float(cal_probs[0])
        top2_prob = float(cal_probs[1]) if n > 1 else 0.0

        # TRUE entropy over temperature-scaled raw logits (fixes min-max compression near 0.92!)
        dist = _softmax(r_sorted, temp=self.config.logit_temp)
        h_norm = normalized_entropy(dist)
        gini = gini_coefficient(dist)
        rw_h = rank_weighted_entropy(dist)

        s_mean = float(np.mean(r_sorted))
        s_std = float(np.std(r_sorted))
        s_var = float(np.var(r_sorted))
        z_score = (top1_logit - s_mean) / (s_std + 1e-6)
        rel_conf = _sigmoid(z_score)

        # Adaptive-k (EMNLP 2025) largest score gap across sorted reranker scores
        if n >= 2:
            gaps = r_sorted[:-1] - r_sorted[1:]
            gap_idx = int(np.argmax(gaps)) + 1  # number of passages before the largest drop
            gap_max = float(np.max(gaps))
        else:
            gap_idx = 1
            gap_max = 0.0

        if n >= 3 and np.std(sparse_scores) > 1e-12 and np.std(dense_scores) > 1e-12:
            corr = spearmanr(sparse_scores, dense_scores).statistic
            sd_corr = float(0.0 if corr is None or np.isnan(corr) else corr)
        else:
            sd_corr = 0.0

        rng = np.random.default_rng(seed)
        orig_dense = dense_scores.astype(np.float64)
        orig_norm = float(np.linalg.norm(orig_dense)) + 1e-12
        cos_list = []
        for _ in range(5):
            noise = rng.normal(0.0, 0.05, size=query_emb.shape).astype(np.float32)
            qp = query_emb + noise
            qp = qp / (np.linalg.norm(qp) + 1e-12)
            p_scores = (chunk_embs @ qp).astype(np.float64)
            cos_list.append(float(np.dot(orig_dense, p_scores) / (orig_norm * (np.linalg.norm(p_scores) + 1e-12))))
        emb_cons = float(np.mean(cos_list))

        top_k = min(5, n)
        if top_k >= 2:
            sub_embs = chunk_embs[order[:top_k]]
            sim = sub_embs @ sub_embs.T
            upper = sim[np.triu_indices(top_k, k=1)]
            dispersion = float(np.clip(1.0 - np.mean(upper), 0.0, 1.0))
        else:
            dispersion = 0.0

        return {
            "ret_top1_logit": top1_logit,
            "ret_top1_prob": top1_prob,
            "ret_top2_prob": top2_prob,
            "ret_logit_margin": float(top1_logit - top2_logit),
            "ret_prob_margin": float(top1_prob - top2_prob),
            "ret_z_score": float(z_score),
            "ret_rel_conf": float(rel_conf),
            "ret_entropy": float(h_norm),
            "ret_gini": float(gini),
            "ret_rw_entropy": float(rw_h),
            "ret_sd_spearman": sd_corr,
            "ret_emb_consistency": emb_cons,
            "ret_top5_dispersion": dispersion,
            "ret_score_std": s_std,
            "ret_score_var": s_var,
            "ret_gap_max": gap_max,
            "ret_gap_idx": float(gap_idx),
            "num_candidates": float(n),
        }

    def retrieve(
        self,
        query: str,
        contexts: List[Dict[str, Any]],
        seed: int = 42,
        hybrid_alpha: Optional[float] = None,
        deterministic: Optional[bool] = None,
        use_full_passages: bool = False,
    ) -> CandidatePool:
        t0 = time.perf_counter()
        alpha = self.config.hybrid_alpha if hybrid_alpha is None else hybrid_alpha
        is_det = self.config.deterministic_retrieval if deterministic is None else deterministic

        units = (
            full_passages(contexts)
            if use_full_passages
            else chunk_passages(
                contexts,
                chunk_size=self.config.chunk_size,
                stride=self.config.chunk_stride,
                min_chunk_tokens=self.config.min_chunk_tokens,
            )
        )
        if not units:
            empty_emb = np.zeros((0, 0), dtype=np.float32)
            return CandidatePool(
                query=query,
                chunks=[],
                chunk_is_gold=[],
                chunk_titles=[],
                chunk_tokens=[],
                query_emb=np.zeros((0,), dtype=np.float32),
                embeddings=empty_emb,
                rerank_scores=np.zeros((0,), dtype=np.float32),
                dense_scores=np.zeros((0,), dtype=np.float32),
                sparse_scores=np.zeros((0,), dtype=np.float32),
                combined_scores=np.zeros((0,), dtype=np.float32),
                ret_features=self._compute_ret_features(
                    np.zeros((0,), dtype=np.float32),
                    empty_emb,
                    np.zeros((0,), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                    seed=seed,
                ),
                retrieval_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        texts = [u["text"] for u in units]
        q_emb = self.cached_embed([query])[0]
        c_embs = self.cached_embed(texts)
        dense_raw = (c_embs @ q_emb).astype(np.float32)

        bm25 = BM25Okapi([t.lower().split() for t in texts])
        sparse_raw = np.asarray(bm25.get_scores(query.lower().split()), dtype=np.float32)
        hybrid = (alpha * _minmax(dense_raw) + (1.0 - alpha) * _minmax(sparse_raw)).astype(np.float32)

        n_all = len(units)
        oversample_k = min(max(self.config.oversample_k, self.config.final_topk), n_all)
        if is_det or oversample_k == n_all:
            pre_idx = np.argsort(-hybrid)[:oversample_k]
        else:
            rng = np.random.default_rng(seed)
            p = _softmax(hybrid, temp=self.config.retrieval_temp)
            pre_idx = rng.choice(n_all, size=oversample_k, replace=False, p=p)
            pre_idx = pre_idx[np.argsort(-hybrid[pre_idx])]

        pre_texts = [texts[int(i)] for i in pre_idx]
        r_order, r_scores = self._reranker.rerank(
            query, pre_texts, topk=min(self.config.final_topk, len(pre_texts))
        )
        final_idx = pre_idx[r_order]

        final_chunks = [units[int(i)]["text"] for i in final_idx]
        final_sup = [bool(units[int(i)]["is_supporting"]) for i in final_idx]
        final_titles = [str(units[int(i)]["title"]) for i in final_idx]
        final_tokens = [int(units[int(i)]["tokens"]) for i in final_idx]
        final_embs = c_embs[final_idx]
        final_dense = dense_raw[final_idx]
        final_sparse = sparse_raw[final_idx]
        final_hybrid = hybrid[final_idx]

        ret_features = self._compute_ret_features(
            query_emb=q_emb,
            chunk_embs=final_embs,
            rerank_scores=r_scores,
            dense_scores=final_dense,
            sparse_scores=final_sparse,
            seed=seed,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        est_ms = max(wall_ms, float(getattr(self._reranker, "last_compute_latency_ms", 0.0)))
        return CandidatePool(
            query=query,
            chunks=final_chunks,
            chunk_is_gold=final_sup,
            chunk_titles=final_titles,
            chunk_tokens=final_tokens,
            query_emb=q_emb,
            embeddings=final_embs,
            rerank_scores=r_scores,
            dense_scores=final_dense,
            sparse_scores=final_sparse,
            combined_scores=final_hybrid,
            ret_features=ret_features,
            retrieval_latency_ms=est_ms,
        )
