"""Evidence grounding (U_grd via DeBERTa NLI) and strictly independent MiniCheck evaluator.

IMPORTANT NON-CIRCULARITY DESIGN:
  - `NLIGrounder` (`MoritzLaurer/deberta-v3-base-mnli-fever-anli`, MIT) provides
    runtime grounding features U_grd used inside DC-UABA / Tri-Factor UQ.
  - `MiniCheckEvaluator` (`lytang/MiniCheck-DeBERTa-v3-Large`, MIT) is strictly
    held out for post-hoc factual consistency evaluation and NEVER enters DC-UABA.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from uncertainty_rag.cache import SQLiteCache, make_key
from uncertainty_rag.config import ExperimentConfig, get_device
from uncertainty_rag.metrics import is_abstention, normalize_answer


def lexical_span_grounding(prediction: str, contexts: Sequence[str]) -> float:
    """Fraction of normalized answer tokens appearing in the retrieved context.

    Audit note: returns 1.0 when `is_abstention(prediction)` is True (so abstentions are
    not penalized as ungrounded spans). Consequently, `span_grounding` MUST NOT be
    interpreted as an unmasked error predictor when wrong abstentions exist (on
    `qwen15b_s42`, raw AUROC predicting error=1 is 0.664 because 76.9% of abstentions
    are errors on answerable questions).
    """
    if is_abstention(prediction) or not contexts:
        return 1.0 if is_abstention(prediction) else 0.0
    p_toks = normalize_answer(prediction).split()
    if not p_toks:
        return 0.0
    ctx_set = set(normalize_answer(" ".join(contexts)).split())
    return float(sum(1 for t in p_toks if t in ctx_set) / len(p_toks))


def _resolve_label_indices(id2label: Dict[int, str]) -> Tuple[int, int, int]:
    """Return (entail_idx, neutral_idx, contra_idx) robustly from HF config."""
    ent_idx = neu_idx = con_idx = None
    for idx, label in id2label.items():
        l = str(label).lower()
        if "entail" in l:
            ent_idx = int(idx)
        elif "neutral" in l:
            neu_idx = int(idx)
        elif "contra" in l:
            con_idx = int(idx)
    if ent_idx is None or neu_idx is None or con_idx is None:
        return 0, 1, 2
    return ent_idx, neu_idx, con_idx


def _make_hypothesis(question: str, prediction: str) -> str:
    return f"The answer to the question '{question}' is {prediction}."


class NLIGrounder:
    """Batched DeBERTa-v3 NLI grounder producing U_grd features backed by SQLite cache."""

    def __init__(
        self,
        model_name: str = "MoritzLaurer/deberta-v3-base-mnli-fever-anli",
        config: Optional[ExperimentConfig] = None,
        cache: Optional[SQLiteCache] = None,
    ):
        self.model_name = model_name
        self.config = config or ExperimentConfig()
        self.cache = cache
        self._tokenizer = None
        self._model = None
        self._device = get_device()
        self._ent_idx = 0
        self._neu_idx = 1
        self._con_idx = 2
        self._calibrated_pair_ms: Optional[float] = None

    def load(self) -> None:
        if self._model is not None:
            return
        if self.config.offline:
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["HF_HUB_OFFLINE"] = "1"
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        load_target = self.model_name
        if self.config.offline:
            try:
                from huggingface_hub import snapshot_download

                load_target = snapshot_download(self.model_name, local_files_only=True)
            except Exception:
                load_target = self.model_name

        self._device = get_device()
        self._tokenizer = AutoTokenizer.from_pretrained(
            load_target, local_files_only=self.config.offline
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(
            load_target,
            local_files_only=self.config.offline,
            use_safetensors=False,
        )
        self._model.to(self._device)
        self._model.eval()
        self._ent_idx, self._neu_idx, self._con_idx = _resolve_label_indices(
            self._model.config.id2label
        )

    def _calibrate_pair_latency(self, sample_pairs: List[Tuple[str, str]]) -> float:
        """One-time uncached timing probe for legacy cache hits lacking latency_ms."""
        import torch

        if self._calibrated_pair_ms is not None:
            return self._calibrated_pair_ms
        probe = sample_pairs[:4]
        if not probe:
            return 0.0
        self.load()
        prems = [p[0] for p in probe]
        hyps = [p[1] for p in probe]
        t0 = time.perf_counter()
        enc = self._tokenizer(
            prems,
            hyps,
            padding=True,
            truncation=True,
            max_length=384,
            return_tensors="pt",
        )
        enc = {k: v.to(self._device) for k, v in enc.items()}
        with torch.no_grad():
            _ = self._model(**enc).logits.float()
        per_ms = (time.perf_counter() - t0) * 1000.0 / max(len(probe), 1)
        self._calibrated_pair_ms = float(per_ms)
        return self._calibrated_pair_ms

    def _score_pairs_with_latency(self, pairs: List[Tuple[str, str]]) -> Tuple[np.ndarray, np.ndarray]:
        """Return (probs (len(pairs), 3), per_pair_uncached_latency_ms (len(pairs),))."""
        import torch

        if not pairs:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float64)

        ns = f"nli:{self.model_name}"
        out = np.zeros((len(pairs), 3), dtype=np.float32)
        pair_lat = np.full(len(pairs), np.nan, dtype=np.float64)
        missing_pos: List[int] = []
        missing_pairs: List[Tuple[str, str]] = []
        missing_keys: List[str] = []
        seen_keys: Dict[str, List[int]] = {}
        fresh_lats: List[float] = []

        for i, (prem, hyp) in enumerate(pairs):
            key = make_key("nli_v1", self.model_name, prem, hyp)
            if self.cache is not None:
                hit = self.cache.get_json(ns, key)
                if hit is not None:
                    if isinstance(hit, dict) and "probs" in hit:
                        out[i] = np.asarray(hit["probs"], dtype=np.float32)
                        lat = hit.get("latency_ms", None)
                        if lat is not None and float(lat) > 0.0:
                            pair_lat[i] = float(lat)
                    else:
                        out[i] = np.asarray(hit, dtype=np.float32)
                    continue
            if key in seen_keys:
                seen_keys[key].append(i)
            else:
                seen_keys[key] = [i]
                missing_pos.append(i)
                missing_pairs.append((prem, hyp))
                missing_keys.append(key)

        if missing_pairs:
            self.load()
            bs = self.config.batch_size_nli
            # Length-sort to eliminate quadratic padding waste on CPU DeBERTa attention
            order = sorted(range(len(missing_pairs)), key=lambda idx: len(missing_pairs[idx][0]) + len(missing_pairs[idx][1]))
            total_batches = (len(order) + bs - 1) // bs
            for b_num, start in enumerate(range(0, len(order), bs), start=1):
                b_indices = order[start : start + bs]
                prems = [missing_pairs[idx][0] for idx in b_indices]
                hyps = [missing_pairs[idx][1] for idx in b_indices]
                bt0 = time.perf_counter()
                enc = self._tokenizer(
                    prems,
                    hyps,
                    padding=True,
                    truncation=True,
                    max_length=384,
                    return_tensors="pt",
                )
                enc = {k: v.to(self._device) for k, v in enc.items()}
                with torch.no_grad():
                    logits = self._model(**enc).logits.float()
                    probs = torch.softmax(logits, dim=-1).cpu().numpy()
                b_ms = (time.perf_counter() - bt0) * 1000.0 / max(len(b_indices), 1)
                fresh_lats.append(float(b_ms))
                to_cache: List[Tuple[str, Dict[str, Any]]] = []
                for j, pr in enumerate(probs):
                    triple = [
                        float(pr[self._ent_idx]),
                        float(pr[self._neu_idx]),
                        float(pr[self._con_idx]),
                    ]
                    key = missing_keys[b_indices[j]]
                    to_cache.append((key, {"probs": triple, "latency_ms": float(b_ms)}))
                    for orig_i in seen_keys[key]:
                        out[orig_i] = triple
                        pair_lat[orig_i] = float(b_ms)
                if self.cache is not None and to_cache:
                    self.cache.set_json_many(ns, to_cache)
                if b_num % 10 == 0 or b_num == total_batches:
                    print(f"  [NLI] batch {b_num}/{total_batches} ({b_ms:.1f} ms/pair)", flush=True)

        # Backfill latency for any legacy cache hits that lacked latency_ms
        if np.isnan(pair_lat).any():
            if fresh_lats:
                fill_ms = float(np.median(fresh_lats))
                self._calibrated_pair_ms = fill_ms
            else:
                fill_ms = self._calibrate_pair_latency(pairs)
            pair_lat = np.where(np.isnan(pair_lat), fill_ms, pair_lat)

        return out, pair_lat

    def _score_pairs(self, pairs: List[Tuple[str, str]]) -> np.ndarray:
        """Return array of shape (len(pairs), 3): [p_entail, p_neutral, p_contra]."""
        probs, _ = self._score_pairs_with_latency(pairs)
        return probs

    def score_batch(
        self,
        items: Sequence[Tuple[str, str, Sequence[str]]],
    ) -> List[Dict[str, float]]:
        """Compute U_grd features for list of (question, prediction, selected_docs)."""
        results: List[Dict[str, float]] = [{} for _ in items]
        all_pairs: List[Tuple[str, str]] = []
        slices: List[Tuple[int, int, int]] = []  # (item_idx, start_full, n_chunks)

        for i, (q, pred, docs) in enumerate(items):
            span_g = lexical_span_grounding(pred, docs)
            if is_abstention(pred) or not docs:
                results[i] = {
                    "nli_max_entail": 0.0,
                    "nli_full_entail": 0.0,
                    "nli_max_contra": 0.0,
                    "nli_mean_neutral": 1.0,
                    "nli_chunk_conflict": 0.0,
                    "span_grounding": float(span_g),
                    "nli_latency_ms": 0.0,
                }
                continue
            hyp = _make_hypothesis(q, pred)
            start = len(all_pairs)
            full_ctx = " ".join(docs)
            all_pairs.append((full_ctx, hyp))
            # Score every passage in the prompt. (Up to v0.3.1 only docs[:2] were read, so
            # nli_max_entail could not react to any evidence added beyond depth 2.)
            sub_docs = list(docs)
            for d in sub_docs:
                all_pairs.append((d, hyp))
            slices.append((i, start, len(sub_docs)))
            results[i] = {"span_grounding": float(span_g)}

        if all_pairs:
            probs, pair_lat = self._score_pairs_with_latency(all_pairs)
            for item_idx, start, n_sub in slices:
                full_p = probs[start]
                sub_p = probs[start + 1 : start + 1 + n_sub]
                item_lat = float(np.sum(pair_lat[start : start + 1 + n_sub]))
                max_ent = float(np.max(sub_p[:, 0])) if n_sub > 0 else float(full_p[0])
                max_con = float(np.max(sub_p[:, 2])) if n_sub > 0 else float(full_p[2])
                mean_neu = float(np.mean(sub_p[:, 1])) if n_sub > 0 else float(full_p[1])
                # Conflict = evidence both supports and contradicts the claim across chunks
                conflict = float(min(max_ent, max_con))
                results[item_idx].update(
                    {
                        "nli_max_entail": max_ent,
                        "nli_full_entail": float(full_p[0]),
                        "nli_max_contra": max(max_con, float(full_p[2])),
                        "nli_mean_neutral": mean_neu,
                        "nli_chunk_conflict": conflict,
                        "nli_latency_ms": item_lat,
                    }
                )

        return results


class MiniCheckEvaluator:
    """Strictly independent factual-consistency verifier (lytang/MiniCheck-DeBERTa-v3-Large, MIT).

    Never used inside DC-UABA or Tri-Factor UQ features.
    """

    def __init__(
        self,
        model_name: str = "lytang/MiniCheck-DeBERTa-v3-Large",
        config: Optional[ExperimentConfig] = None,
        cache: Optional[SQLiteCache] = None,
    ):
        self.model_name = model_name
        self.config = config or ExperimentConfig()
        self.cache = cache
        self._tokenizer = None
        self._model = None
        self._device = get_device()
        self._support_idx = 1

    def load(self) -> None:
        if self._model is not None:
            return
        if self.config.offline:
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["HF_HUB_OFFLINE"] = "1"
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        load_target = self.model_name
        if self.config.offline:
            try:
                from huggingface_hub import snapshot_download

                load_target = snapshot_download(self.model_name, local_files_only=True)
            except Exception:
                load_target = self.model_name

        self._device = get_device()
        self._tokenizer = AutoTokenizer.from_pretrained(
            load_target, local_files_only=self.config.offline
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(
            load_target,
            local_files_only=self.config.offline,
            use_safetensors=False,
        )
        self._model.to(self._device)
        self._model.eval()
        id2label = getattr(self._model.config, "id2label", {})
        self._support_idx = 1
        for idx, lbl in id2label.items():
            l = str(lbl).lower()
            if "support" in l or "entail" in l or "yes" in l or l == "1":
                self._support_idx = int(idx)
                break

    def score_batch(
        self,
        items: Sequence[Tuple[str, str, Sequence[str]]],
    ) -> List[float]:
        """Return independent factual support probability in [0, 1] for each (q, pred, docs).

        Scores the claim against each individual selected passage (up to top-3) AND
        against the concatenated top-2 passages (for 2-hop synthesis), returning the max.
        This avoids 512-token truncation hiding the supporting sentence in multi-passage prompts.
        """
        import torch

        if not items:
            return []

        ns = f"minicheck:{self.model_name}"
        out: List[float] = [0.0] * len(items)
        item_slices: List[Tuple[int, List[int]]] = []
        all_pairs: List[Tuple[str, str]] = []
        all_keys: List[str] = []
        pair_scores: List[Optional[float]] = []

        missing_pairs: List[Tuple[str, str]] = []
        missing_keys: List[str] = []
        seen_keys: Dict[str, List[int]] = {}

        for i, (q, pred, docs) in enumerate(items):
            if is_abstention(pred):
                out[i] = 1.0
                continue
            if not docs:
                out[i] = 0.0
                continue
            claim = _make_hypothesis(q, pred)
            candidates = [d for d in list(docs[:3]) if d.strip()]
            if len(docs) >= 2:
                candidates.append(" ".join(docs[:2]))
            idxs: List[int] = []
            for doc_text in candidates:
                key = make_key("mc_v2", self.model_name, doc_text, claim)
                pos = len(all_pairs)
                all_pairs.append((doc_text, claim))
                all_keys.append(key)
                idxs.append(pos)
                if self.cache is not None:
                    hit = self.cache.get_json(ns, key)
                    if hit is not None:
                        pair_scores.append(float(hit))
                        continue
                pair_scores.append(None)
                if key in seen_keys:
                    seen_keys[key].append(pos)
                else:
                    seen_keys[key] = [pos]
                    missing_pairs.append((doc_text, claim))
                    missing_keys.append(key)
            item_slices.append((i, idxs))

        if missing_pairs:
            self.load()
            bs = self.config.batch_size_minicheck
            order = sorted(range(len(missing_pairs)), key=lambda idx: len(missing_pairs[idx][0]) + len(missing_pairs[idx][1]))
            total_batches = (len(order) + bs - 1) // bs
            for b_num, start in enumerate(range(0, len(order), bs), start=1):
                b_indices = order[start : start + bs]
                docs_b = [missing_pairs[idx][0] for idx in b_indices]
                claims_b = [missing_pairs[idx][1] for idx in b_indices]
                enc = self._tokenizer(
                    docs_b,
                    claims_b,
                    padding=True,
                    truncation=True,
                    max_length=384,
                    return_tensors="pt",
                )
                enc = {k: v.to(self._device) for k, v in enc.items()}
                with torch.no_grad():
                    logits = self._model(**enc).logits.float()
                    if logits.shape[-1] == 1:
                        probs = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
                    else:
                        probs = torch.softmax(logits, dim=-1)[:, self._support_idx].cpu().numpy()
                to_cache: List[Tuple[str, float]] = []
                for j, p in enumerate(probs):
                    val = float(p)
                    key = missing_keys[b_indices[j]]
                    to_cache.append((key, val))
                    for orig_pos in seen_keys[key]:
                        pair_scores[orig_pos] = val
                if self.cache is not None and to_cache:
                    self.cache.set_json_many(ns, to_cache)
                if b_num % 10 == 0 or b_num == total_batches:
                    print(f"  [MiniCheck] batch {b_num}/{total_batches}", flush=True)

        for item_i, idxs in item_slices:
            vals = [pair_scores[p] for p in idxs if pair_scores[p] is not None]
            out[item_i] = float(max(vals)) if vals else 0.0

        return out
