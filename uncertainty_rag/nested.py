"""Truly nested prompt context construction and causal cross-depth answer stability features."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from uncertainty_rag.metrics import _single_f1, is_abstention, normalize_answer
from uncertainty_rag.retriever import CandidatePool
from uncertainty_rag.token_util import token_length


@dataclass
class NestedContext:
    depth_k: int
    passages: List[str]
    is_supporting: List[bool]
    titles: List[str]
    used_tokens: int
    trimmed_last: bool


def _trim_to_token_budget(text: str, max_tokens: int) -> str:
    """Trim a single trailing passage to fit strictly within `max_tokens`."""
    if max_tokens <= 0:
        return ""
    if token_length(text) <= max_tokens:
        return text
    words = text.split()
    lo, hi = 0, len(words)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = " ".join(words[:mid])
        if token_length(cand) <= max_tokens:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best.strip()


def build_nested_context(
    pool: CandidatePool,
    depth_k: int,
    max_context_tokens: int = 512,
) -> NestedContext:
    """Build strictly nested context from the top `depth_k` reranked passages.

    Guarantee:
      - Higher-ranked passages are preserved verbatim in rank order.
      - Only the LAST included passage may be trimmed if adding it exceeds `max_context_tokens`.
      - For any k1 < k2, every full passage included at k1 appears verbatim in the exact same
        position at k2.
    """
    k = max(0, min(int(depth_k), len(pool)))
    passages: List[str] = []
    is_sup: List[bool] = []
    titles: List[str] = []
    used = 0
    trimmed_last = False

    for i in range(k):
        text = pool.chunks[i]
        t_len = int(pool.chunk_tokens[i])
        if used + t_len <= max_context_tokens:
            passages.append(text)
            is_sup.append(bool(pool.chunk_is_gold[i]))
            titles.append(str(pool.chunk_titles[i]))
            used += t_len
        else:
            rem = max_context_tokens - used
            if rem >= 8:
                trimmed = _trim_to_token_budget(text, rem)
                if trimmed:
                    passages.append(trimmed)
                    is_sup.append(bool(pool.chunk_is_gold[i]))
                    titles.append(str(pool.chunk_titles[i]))
                    used += token_length(trimmed)
                    trimmed_last = True
            break

    return NestedContext(
        depth_k=int(depth_k),
        passages=passages,
        is_supporting=is_sup,
        titles=titles,
        used_tokens=int(used),
        trimmed_last=trimmed_last,
    )


def compute_cross_depth_stability(
    prev_rec: Optional[Dict[str, Any]],
    curr_rec: Dict[str, Any],
    prev_emb: Optional[np.ndarray] = None,
    curr_emb: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute causal cross-depth trajectory features between depth k_{t-1} and k_t."""
    if prev_rec is None:
        return {
            "stab_has_prev": 0.0,
            "stab_exact": 0.0,
            "stab_f1": 0.0,
            "stab_embed_cos": 0.0,
            "stab_nll_delta": 0.0,
            "stab_ent_delta": 0.0,
            "stab_margin_delta": 0.0,
            "stab_entail_delta": 0.0,
            "stab_abstain_flip": 0.0,
            "stab_prev_abstain": 0.0,
            "stab_x_entail": 0.0,
            "stab_x_ungrounded": 0.0,
            "flipped_x_ungrounded": 0.0,
        }

    p_prev = str(prev_rec.get("prediction", ""))
    p_curr = str(curr_rec.get("prediction", ""))
    prev_abs = 1.0 if is_abstention(p_prev) else 0.0
    curr_abs = 1.0 if is_abstention(p_curr) else 0.0

    exact = 1.0 if normalize_answer(p_prev) == normalize_answer(p_curr) else 0.0
    f1_agree = float(_single_f1(p_curr, p_prev))
    curr_entail = float(np.clip(curr_rec.get("nli_max_entail", 0.0), 0.0, 1.0))

    if prev_emb is not None and curr_emb is not None and prev_emb.size and curr_emb.size:
        denom = float(np.linalg.norm(prev_emb) * np.linalg.norm(curr_emb)) + 1e-12
        emb_cos = float(np.clip(np.dot(prev_emb, curr_emb) / denom, -1.0, 1.0))
    else:
        emb_cos = f1_agree

    return {
        "stab_has_prev": 1.0,
        "stab_exact": exact,
        "stab_f1": f1_agree,
        "stab_embed_cos": emb_cos,
        "stab_nll_delta": float(curr_rec.get("gen_nll", 0.0)) - float(prev_rec.get("gen_nll", 0.0)),
        "stab_ent_delta": float(curr_rec.get("gen_token_entropy", 0.0)) - float(prev_rec.get("gen_token_entropy", 0.0)),
        "stab_margin_delta": float(curr_rec.get("gen_logit_margin", 0.0)) - float(prev_rec.get("gen_logit_margin", 0.0)),
        "stab_entail_delta": float(curr_rec.get("nli_max_entail", 0.0)) - float(prev_rec.get("nli_max_entail", 0.0)),
        "stab_abstain_flip": abs(curr_abs - prev_abs),
        "stab_prev_abstain": prev_abs,
        # Strictly non-abstaining causal interaction terms separating convergence, lock-in, & fragility
        "stab_x_entail": float(exact * curr_entail * (1.0 - curr_abs)),
        "stab_x_ungrounded": float(exact * (1.0 - curr_entail) * (1.0 - curr_abs)),
        "flipped_x_ungrounded": float((1.0 - exact) * (1.0 - curr_entail) * (1.0 - curr_abs)),
    }
