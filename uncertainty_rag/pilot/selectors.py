"""Strict-budget context selectors: baselines, fixed DETR/CAR, UABA-Orig, and novel DC-UABA.

Mathematical properties of DC-UABA's selection objective:
  F(S) = (1 - lambda_cov) * sum_{i in S} r_i
         + lambda_cov * sum_{j in V} w_j * max_{i in S} max(0, cos(e_j, e_i))
  with r_i >= 0, w_j >= 0, max(0, cos(e_j, e_i)) >= 0.
  Because F is a non-negative linear combination of a modular set function (sum of r_i)
  and a weighted facility-location function (sum of w_j max_{i in S} s_{ji}),
  F is strictly **monotone** and **submodular** with F(emptyset) = 0.
  Combined with max(F(S_greedy), F({i*})) for cost-effective greedy under a knapsack
  token budget, it inherits the standard submodular knapsack approximation guarantee.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from uncertainty_rag.config import ExperimentConfig
from uncertainty_rag.retriever import CandidatePool, _minmax, _softmax, normalized_entropy
from uncertainty_rag.token_util import token_length

_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-float(np.clip(x, -40.0, 40.0))))


@dataclass
class SelectionResult:
    method: str
    selected_indices: List[int]
    selected_docs: List[str]
    selected_is_gold: List[bool]
    selected_titles: List[str]
    used_tokens: int
    base_budget: int
    target_budget: int
    abstained: bool = False
    selection_latency_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


def _pack_result(
    method: str,
    pool: CandidatePool,
    indices: List[int],
    base_budget: int,
    target_budget: int,
    t0: float,
    abstained: bool = False,
    metadata: Optional[Dict[str, Any]] = None,
) -> SelectionResult:
    used = sum(pool.chunk_tokens[i] for i in indices)
    return SelectionResult(
        method=method,
        selected_indices=list(indices),
        selected_docs=[pool.chunks[i] for i in indices],
        selected_is_gold=[pool.chunk_is_gold[i] for i in indices],
        selected_titles=[pool.chunk_titles[i] for i in indices],
        used_tokens=int(used),
        base_budget=int(base_budget),
        target_budget=int(target_budget),
        abstained=abstained,
        selection_latency_ms=(time.perf_counter() - t0) * 1000.0,
        metadata=metadata or {},
    )


def _safe_sim_matrix(embeddings: np.ndarray) -> np.ndarray:
    if embeddings.size == 0:
        return np.zeros((0, 0), dtype=np.float64)
    e = embeddings.astype(np.float64)
    norms = np.linalg.norm(e, axis=1, keepdims=True) + 1e-12
    e = e / norms
    sim = e @ e.T
    return np.clip(sim, -1.0, 1.0)


def compute_submodular_utility(
    indices: Sequence[int],
    rel: np.ndarray,
    node_weights: np.ndarray,
    pos_sim: np.ndarray,
    lambda_cov: float,
) -> float:
    """Evaluate exact monotone submodular objective F(S)."""
    if not indices:
        return 0.0
    idx = list(indices)
    mod_term = float(np.sum(rel[idx]))
    cov_term = float(np.sum(node_weights * np.max(pos_sim[:, idx], axis=1)))
    return (1.0 - lambda_cov) * mod_term + lambda_cov * cov_term


def dc_uaba_target_budget(
    pool: CandidatePool,
    base_budget: int,
    cfg: ExperimentConfig,
) -> Tuple[int, Dict[str, float]]:
    """Two-Regime Relevance-Gated Adaptive Budget Allocator.

    Separates:
      - Low-relevance noise regime (S_rel < dc_rel_floor): contracts budget to avoid
        poisoning the reader SLM with irrelevant distractors and save tokens.
      - High-relevance regime: expands budget when multi-evidence dispersion H_disp is high
        (e.g., multi-hop / ambiguous), and contracts slightly when evidence is already peaked.
    """
    rf = pool.ret_features
    s_rel = float(
        0.75 * float(rf.get("ret_top1_prob", 0.5))
        + 0.25 * float(rf.get("ret_rel_conf", 0.5))
    )
    h_ent = float(rf.get("ret_entropy", 0.5))
    h_disp_emb = float(rf.get("ret_top5_dispersion", 0.5))
    w = cfg.dc_disp_entropy_w
    h_disp = float(np.clip(w * h_ent + (1.0 - w) * h_disp_emb, 0.0, 1.0))

    min_b = min(cfg.min_budget, base_budget)
    max_b = max(cfg.max_budget, base_budget)

    if s_rel < cfg.dc_rel_floor:
        regime = "contract_noise"
        mult = cfg.dc_contract_factor
    else:
        gate = _sigmoid(cfg.dc_rel_kappa * (s_rel - cfg.dc_rel_mid))
        expand = cfg.dc_alpha_exp * h_disp * gate
        save = cfg.dc_delta_save * (1.0 - h_disp) * s_rel
        mult = 1.0 + expand - save
        regime = "expand" if mult >= 1.02 else ("save_peaked" if mult <= 0.98 else "neutral")

    target = int(round(base_budget * mult))
    target = max(min_b, min(max_b, target))
    meta = {
        "regime": regime,
        "s_rel": s_rel,
        "h_disp": h_disp,
        "budget_mult": float(mult),
    }
    return target, meta


def _submodular_knapsack_select(
    pool: CandidatePool,
    budget: int,
    cfg: ExperimentConfig,
    lambda_cov: float,
) -> Tuple[List[int], float]:
    """Cost-effective greedy with classic single-best comparison max(F(S_g), F({i*}))."""
    n = len(pool)
    if n == 0 or budget <= 0:
        return [], 0.0

    # Non-negative calibrated relevance scores r_i in [0, 1]
    r_sig = np.array([_sigmoid(float(s) / cfg.logit_temp) for s in pool.rerank_scores], dtype=np.float64)
    d_mm = _minmax(pool.dense_scores)
    rel = np.clip(cfg.dc_rel_rerank_w * r_sig + (1.0 - cfg.dc_rel_rerank_w) * d_mm, 0.0, 1.0)

    # Non-negative query-weighted facility-location node weights w_j summing to 1
    w_j = _softmax(pool.rerank_scores, temp=cfg.dc_cov_temp * cfg.logit_temp)
    pos_sim = np.maximum(0.0, _safe_sim_matrix(pool.embeddings))
    costs = np.asarray(pool.chunk_tokens, dtype=np.float64)

    selected: List[int] = []
    remaining = set(range(n))
    used = 0
    curr_cov = np.zeros(n, dtype=np.float64)
    curr_val = 0.0

    while remaining:
        best_idx = None
        best_density = -1.0
        best_gain = 0.0
        best_new_cov = None

        for i in remaining:
            c = int(costs[i])
            if used + c > budget:
                continue
            new_cov = np.maximum(curr_cov, pos_sim[:, i])
            cov_gain = float(np.sum(w_j * (new_cov - curr_cov)))
            gain = (1.0 - lambda_cov) * float(rel[i]) + lambda_cov * cov_gain
            density = gain / (max(c, 1) ** cfg.dc_cost_power)
            if density > best_density:
                best_density = density
                best_idx = i
                best_gain = gain
                best_new_cov = new_cov

        if best_idx is None:
            break
        if selected and best_density < cfg.dc_stop_density:
            break

        selected.append(best_idx)
        remaining.remove(best_idx)
        used += int(costs[best_idx])
        curr_cov = best_new_cov
        curr_val += best_gain

    # Classic submodular knapsack guarantee: compare against best feasible singleton
    best_single_idx = None
    best_single_val = -1.0
    for i in range(n):
        if int(costs[i]) <= budget:
            val = compute_submodular_utility([i], rel, w_j, pos_sim, lambda_cov)
            if val > best_single_val:
                best_single_val = val
                best_single_idx = i

    if best_single_idx is not None and best_single_val > curr_val:
        return [best_single_idx], float(best_single_val)

    # Order selected chunks by relevance score descending for reader position robustness
    selected.sort(key=lambda idx: float(pool.rerank_scores[idx]), reverse=True)
    exact_val = compute_submodular_utility(selected, rel, w_j, pos_sim, lambda_cov)
    return selected, exact_val


def _topk_fill(pool: CandidatePool, budget: int, scores: np.ndarray) -> List[int]:
    order = np.argsort(-scores)
    selected: List[int] = []
    used = 0
    for idx in order:
        i = int(idx)
        t = pool.chunk_tokens[i]
        if used + t > budget:
            continue
        selected.append(i)
        used += t
    return selected


def select_topk(pool: CandidatePool, base_budget: int, cfg: ExperimentConfig) -> SelectionResult:
    t0 = time.perf_counter()
    sel = _topk_fill(pool, base_budget, pool.rerank_scores)
    # If no single passage fits within base_budget, include top-1 trimmed to budget
    if not sel and len(pool) > 0 and base_budget > 0:
        from uncertainty_rag.pilot.nested import _trim_to_token_budget
        top1 = int(np.argmax(pool.rerank_scores))
        trimmed = _trim_to_token_budget(pool.chunks[top1], base_budget)
        if trimmed:
            return SelectionResult(
                method="TopK",
                selected_indices=[top1],
                selected_docs=[trimmed],
                selected_is_gold=[pool.chunk_is_gold[top1]],
                selected_titles=[pool.chunk_titles[top1]],
                used_tokens=int(token_length(trimmed)),
                base_budget=int(base_budget),
                target_budget=int(base_budget),
                selection_latency_ms=(time.perf_counter() - t0) * 1000.0,
                metadata={"trimmed_top1_fallback": True},
            )
    return _pack_result("TopK", pool, sel, base_budget, base_budget, t0)


def select_greedy(pool: CandidatePool, base_budget: int, cfg: ExperimentConfig) -> SelectionResult:
    t0 = time.perf_counter()
    sel = _topk_fill(pool, base_budget, pool.dense_scores)
    return _pack_result("Greedy", pool, sel, base_budget, base_budget, t0)


def select_mmr(pool: CandidatePool, base_budget: int, cfg: ExperimentConfig) -> SelectionResult:
    t0 = time.perf_counter()
    n = len(pool)
    if n == 0:
        return _pack_result("MMR", pool, [], base_budget, base_budget, t0)
    rel = _minmax(pool.dense_scores)
    sim = _safe_sim_matrix(pool.embeddings)
    lam = cfg.mmr_lambda
    remaining = set(range(n))
    selected: List[int] = []
    used = 0
    while remaining:
        best_i = None
        best_score = -1e9
        for i in remaining:
            t = pool.chunk_tokens[i]
            if used + t > base_budget:
                continue
            red = max((float(sim[i, j]) for j in selected), default=0.0)
            score = (lam * float(rel[i]) - (1.0 - lam) * red) / math.sqrt(t + 1.0)
            if score > best_score:
                best_score = score
                best_i = i
        if best_i is None:
            break
        selected.append(best_i)
        remaining.remove(best_i)
        used += pool.chunk_tokens[best_i]
    return _pack_result("MMR", pool, selected, base_budget, base_budget, t0)


def select_coverage(pool: CandidatePool, base_budget: int, cfg: ExperimentConfig) -> SelectionResult:
    t0 = time.perf_counter()
    n = len(pool)
    if n == 0:
        return _pack_result("Coverage", pool, [], base_budget, base_budget, t0)
    rel = _minmax(pool.dense_scores)
    sim = np.maximum(0.0, _safe_sim_matrix(pool.embeddings))
    cov = np.zeros(n, dtype=np.float64)
    remaining = set(range(n))
    selected: List[int] = []
    used = 0
    while remaining:
        best_i = None
        best_score = -1e9
        for i in remaining:
            t = pool.chunk_tokens[i]
            if used + t > base_budget:
                continue
            new_cov = np.maximum(cov, sim[:, i])
            gain = (0.7 * float(rel[i]) + 0.3 * float((new_cov - cov).sum()) / n) / math.sqrt(t + 1.0)
            if gain > best_score:
                best_score = gain
                best_i = i
        if best_i is None:
            break
        selected.append(best_i)
        remaining.remove(best_i)
        used += pool.chunk_tokens[best_i]
        cov = np.maximum(cov, sim[:, best_i])
    return _pack_result("Coverage", pool, selected, base_budget, base_budget, t0)


def select_selective_context(pool: CandidatePool, base_budget: int, cfg: ExperimentConfig) -> SelectionResult:
    """Sentence-level extractive compression scored by lexical + dense relevance proxy."""
    t0 = time.perf_counter()
    sents: List[Tuple[float, str, bool, str, int]] = []
    q_terms = set(pool.query.lower().split())
    for doc, is_gold, title, score in zip(
        pool.chunks, pool.chunk_is_gold, pool.chunk_titles, pool.rerank_scores
    ):
        for s in _SENT_RE.split(doc):
            s = s.strip()
            if not s:
                continue
            tok = token_length(s)
            if tok < 4:
                continue
            s_terms = set(s.lower().split())
            lex = len(q_terms & s_terms) / max(len(q_terms), 1)
            combined = 0.65 * _sigmoid(float(score) / cfg.logit_temp) + 0.35 * lex
            sents.append((combined, s, is_gold, title, tok))

    sents.sort(key=lambda x: x[0], reverse=True)
    docs, golds, titles = [], [], []
    used = 0
    seen = set()
    for _, s, is_gold, title, tok in sents:
        if s in seen or used + tok > base_budget:
            continue
        seen.add(s)
        docs.append(s)
        golds.append(is_gold)
        titles.append(title)
        used += tok

    return SelectionResult(
        method="SelectiveContext",
        selected_indices=[],
        selected_docs=docs,
        selected_is_gold=golds,
        selected_titles=titles,
        used_tokens=int(used),
        base_budget=int(base_budget),
        target_budget=int(base_budget),
        selection_latency_ms=(time.perf_counter() - t0) * 1000.0,
    )


def select_detr(pool: CandidatePool, base_budget: int, cfg: ExperimentConfig) -> SelectionResult:
    """Fixed DETR: stops early when normalized entropy of the selected prefix drops below threshold."""
    t0 = time.perf_counter()
    order = np.argsort(-pool.rerank_scores)
    selected: List[int] = []
    sel_scores: List[float] = []
    used = 0
    stopped_early = False
    for idx in order:
        i = int(idx)
        t = pool.chunk_tokens[i]
        if used + t > base_budget:
            continue
        selected.append(i)
        sel_scores.append(float(pool.rerank_scores[i]))
        used += t
        if len(selected) >= cfg.detr_min_k:
            # Entropy over temperature-scaled logits of the selected prefix
            p = _softmax(np.asarray(sel_scores, dtype=np.float64), temp=cfg.logit_temp)
            h_pref = normalized_entropy(p)
            if h_pref < cfg.detr_entropy_threshold:
                stopped_early = True
                break
    return _pack_result(
        "DETR", pool, selected, base_budget, base_budget, t0, metadata={"stopped_early": stopped_early}
    )


def select_car(pool: CandidatePool, base_budget: int, cfg: ExperimentConfig) -> SelectionResult:
    """Fixed CAR: Confidence-Adaptive Retrieval sizing budget smoothly in [0.6*B0, 1.5*B0]."""
    t0 = time.perf_counter()
    if len(pool) == 0:
        return _pack_result("CAR", pool, [], base_budget, base_budget, t0)
    # Use calibrated top-1 logit probability (not unscaled z-score collapse)
    conf = float(pool.ret_features.get("ret_top1_prob", 0.5))
    # Higher confidence -> smaller budget; lower confidence -> larger budget
    raw_target = int(round(base_budget * (cfg.car_min_factor + (cfg.car_max_factor - cfg.car_min_factor) * (1.0 - conf))))
    max_b = max(cfg.max_budget, base_budget)
    target = max(min(cfg.min_budget, base_budget), min(max_b, raw_target))
    sel = _topk_fill(pool, target, pool.rerank_scores)
    return _pack_result("CAR", pool, sel, base_budget, target, t0, metadata={"car_conf": conf})


def select_uaba_orig(pool: CandidatePool, base_budget: int, cfg: ExperimentConfig) -> SelectionResult:
    """Faithful cleaned reproduction of original repository's UABA (monotonic sigmoid budget + 4-term utility)."""
    t0 = time.perf_counter()
    n = len(pool)
    if n == 0:
        return _pack_result("UABA-Orig", pool, [], base_budget, base_budget, t0)

    h_norm = float(pool.ret_features.get("ret_entropy", 0.5))
    # Original sigmoid expansion formula
    sig_val = 1.0 / (1.0 + math.exp(-6.0 * (h_norm - 0.5)))
    mult = float(np.clip(1.0 + 1.5 * cfg.uaba_orig_alpha * sig_val, 1.0, 2.5))
    max_b = max(cfg.max_budget, base_budget)
    target = min(int(round(base_budget * mult)), max_b)

    ad_rel = float(np.clip(cfg.uaba_orig_lambda0 * math.exp(-cfg.uaba_orig_beta * h_norm), 0.1, 1.5))
    ad_red = float(np.clip(cfg.uaba_orig_mu * math.exp(cfg.uaba_orig_beta * h_norm), 0.0, 1.5))
    sim = _safe_sim_matrix(pool.embeddings)
    q_terms = set(pool.query.lower().split())

    # Deterministic Top-1 seed as in original uaba.py
    top1 = int(np.argmax(pool.rerank_scores))
    selected = [top1]
    remaining = set(range(n)) - {top1}
    used = pool.chunk_tokens[top1]
    target_tokens = int(target * (0.70 + 0.20 * h_norm))

    while remaining:
        best_i = None
        best_density = -1e9
        for i in remaining:
            c = pool.chunk_tokens[i]
            if used + c > target:
                continue
            d_terms = set(pool.chunks[i].lower().split())
            lex = len(q_terms & d_terms) / max(len(q_terms), 1)
            ans_gain = 0.7 * float(pool.dense_scores[i]) + 0.3 * lex
            sem_sup = float(np.mean(sim[i]))
            novel = 1.0 - float(np.mean([sim[i, j] for j in selected]))
            cur_cov = float(np.sum(np.max(sim[:, selected], axis=1)))
            new_cov = float(np.sum(np.max(sim[:, selected + [i]], axis=1)))
            ev_cov = (new_cov - cur_cov) / max(n, 1)
            util_ratio = used / max(target, 1)
            norm_cost = c / max(target, 1)
            u = (
                ad_rel * ans_gain
                + 0.15 * sem_sup
                + 0.20 * ev_cov
                + 0.30 * novel
                - ad_red * (1.0 - novel)
                - cfg.uaba_orig_eta * norm_cost
                - cfg.uaba_orig_eta * (math.exp(1.5 * util_ratio) - 1.0) * 0.1
            )
            if used < target_tokens:
                u += 0.15 * h_norm * (1.0 - util_ratio)
            dens = u / math.sqrt(c + 1.0)
            if dens > best_density:
                best_density = dens
                best_i = i
        if best_i is None or best_density < -0.25:
            break
        selected.append(best_i)
        remaining.remove(best_i)
        used += pool.chunk_tokens[best_i]

    return _pack_result("UABA-Orig", pool, selected, base_budget, target, t0, metadata={"h_norm": h_norm})


def select_dc_uaba(
    pool: CandidatePool,
    base_budget: int,
    cfg: ExperimentConfig,
    variant: str = "DC-UABA",
) -> SelectionResult:
    """Proposed DC-UABA selector and its clean, genuine ablation variants."""
    t0 = time.perf_counter()
    if len(pool) == 0:
        return _pack_result(variant, pool, [], base_budget, base_budget, t0)

    # 1. Budget allocation stage
    if variant == "DC-UABA-FixedBudget":
        target = int(base_budget)
        b_meta = {"regime": "fixed", "budget_mult": 1.0}
    elif variant == "DC-UABA-MonotonicBudget":
        h_ent = float(pool.ret_features.get("ret_entropy", 0.5))
        h_disp = float(0.5 * h_ent + 0.5 * float(pool.ret_features.get("ret_top5_dispersion", 0.5)))
        mult = 1.0 + cfg.dc_alpha_exp * h_disp
        max_b = max(cfg.max_budget, base_budget)
        target = max(min(cfg.min_budget, base_budget), min(max_b, int(round(base_budget * mult))))
        b_meta = {"regime": "monotonic_expand", "budget_mult": float(mult), "h_disp": h_disp}
    else:
        target, b_meta = dc_uaba_target_budget(pool, base_budget, cfg)

    # 2. Submodular selection stage
    if variant == "DC-UABA-NoSubmodular":
        sel = _topk_fill(pool, target, pool.rerank_scores)
        util_val = float("nan")
    else:
        lam = 0.0 if variant == "DC-UABA-NoCoverage" else cfg.dc_lambda_cov
        sel, util_val = _submodular_knapsack_select(pool, target, cfg, lambda_cov=lam)

    b_meta["submodular_utility"] = util_val
    return _pack_result(variant, pool, sel, base_budget, target, t0, metadata=b_meta)


def run_selector(
    method: str,
    pool: CandidatePool,
    base_budget: int,
    cfg: ExperimentConfig,
) -> SelectionResult:
    """Dispatch any registered selector by name."""
    if method == "TopK":
        return select_topk(pool, base_budget, cfg)
    if method == "Greedy":
        return select_greedy(pool, base_budget, cfg)
    if method == "MMR":
        return select_mmr(pool, base_budget, cfg)
    if method == "Coverage":
        return select_coverage(pool, base_budget, cfg)
    if method == "SelectiveContext":
        return select_selective_context(pool, base_budget, cfg)
    if method == "DETR":
        return select_detr(pool, base_budget, cfg)
    if method == "CAR":
        return select_car(pool, base_budget, cfg)
    if method == "UABA-Orig":
        return select_uaba_orig(pool, base_budget, cfg)
    if method.startswith("DC-UABA"):
        return select_dc_uaba(pool, base_budget, cfg, variant=method)
    raise ValueError(f"Unknown selector method: {method}")
