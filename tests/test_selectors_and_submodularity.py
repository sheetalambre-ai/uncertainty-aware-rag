import numpy as np
import pytest

from uncertainty_rag.config import ExperimentConfig
from uncertainty_rag.retriever import CandidatePool
from uncertainty_rag.selectors import (
    compute_submodular_utility,
    dc_uaba_target_budget,
    run_selector,
)


def _make_synthetic_pool(
    n: int = 10,
    rerank_scores=None,
    rel_conf: float = 0.75,
    entropy: float = 0.7,
    dispersion: float = 0.65,
    seed: int = 42,
) -> CandidatePool:
    rng = np.random.default_rng(seed)
    embs = rng.normal(size=(n, 16)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    if rerank_scores is None:
        rerank_scores = np.linspace(4.0, -2.0, n).astype(np.float32)
    else:
        rerank_scores = np.asarray(rerank_scores, dtype=np.float32)
    dense = np.linspace(0.9, 0.2, n).astype(np.float32)
    sparse = np.linspace(5.0, 0.1, n).astype(np.float32)
    chunks = [f"Sentence {i} explains topic {i} clearly. It adds useful detail for QA." for i in range(n)]
    tokens = [25 + (i % 4) * 15 for i in range(n)]
    is_gold = [i in (0, 3) for i in range(n)]
    titles = [f"Doc_{i}" for i in range(n)]
    rf = {
        "ret_top1_logit": float(rerank_scores[0]),
        "ret_top1_prob": float(1.0 / (1.0 + np.exp(-rerank_scores[0] / 2.0))),
        "ret_top2_prob": float(1.0 / (1.0 + np.exp(-rerank_scores[1] / 2.0))),
        "ret_logit_margin": float(rerank_scores[0] - rerank_scores[1]),
        "ret_prob_margin": 0.2,
        "ret_z_score": 1.0,
        "ret_rel_conf": float(rel_conf),
        "ret_entropy": float(entropy),
        "ret_gini": 0.3,
        "ret_rw_entropy": float(entropy),
        "ret_sd_spearman": 0.6,
        "ret_emb_consistency": 0.95,
        "ret_top5_dispersion": float(dispersion),
        "ret_score_std": float(np.std(rerank_scores)),
        "num_candidates": float(n),
    }
    return CandidatePool(
        query="What does sentence 0 explain?",
        chunks=chunks,
        chunk_is_gold=is_gold,
        chunk_titles=titles,
        chunk_tokens=tokens,
        query_emb=embs[0],
        embeddings=embs,
        rerank_scores=rerank_scores,
        dense_scores=dense,
        sparse_scores=sparse,
        combined_scores=dense,
        ret_features=rf,
    )


def test_submodularity_and_monotonicity():
    rng = np.random.default_rng(7)
    n = 8
    embs = rng.normal(size=(n, 12))
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    pos_sim = np.maximum(0.0, embs @ embs.T)
    rel = rng.uniform(0.0, 1.0, size=n)
    w = rng.dirichlet(np.ones(n))
    lam = 0.4

    assert compute_submodular_utility([], rel, w, pos_sim, lam) == 0.0
    # Check diminishing returns for all A subset B and e not in B
    for _ in range(50):
        perm = rng.permutation(n).tolist()
        k_a = int(rng.integers(0, 3))
        k_b = int(rng.integers(k_a, 5))
        e = perm[5]
        A = perm[:k_a]
        B = perm[:k_b]
        fA = compute_submodular_utility(A, rel, w, pos_sim, lam)
        fAe = compute_submodular_utility(A + [e], rel, w, pos_sim, lam)
        fB = compute_submodular_utility(B, rel, w, pos_sim, lam)
        fBe = compute_submodular_utility(B + [e], rel, w, pos_sim, lam)
        assert fAe >= fA - 1e-12  # monotonicity
        assert fB >= fA - 1e-12
        assert (fAe - fA) >= (fBe - fB) - 1e-12  # exact submodularity


def test_two_regime_budget_gating():
    cfg = ExperimentConfig()
    # Low-relevance noise regime -> MUST contract below base_budget
    p_noise = _make_synthetic_pool(rel_conf=0.30, entropy=0.95, dispersion=0.95)
    p_noise.ret_features["ret_top1_prob"] = 0.25
    t_noise, m_noise = dc_uaba_target_budget(p_noise, base_budget=200, cfg=cfg)
    assert m_noise["regime"] == "contract_noise"
    assert t_noise < 200

    # High-relevance even with high z-score MUST still contract if absolute ret_top1_prob is very low
    p_abs_low = _make_synthetic_pool(rel_conf=0.90, entropy=0.90, dispersion=0.90)
    p_abs_low.ret_features["ret_top1_prob"] = 0.15
    t_abs_low, m_abs_low = dc_uaba_target_budget(p_abs_low, base_budget=200, cfg=cfg)
    assert m_abs_low["regime"] == "contract_noise"
    assert t_abs_low < 200

    # High-relevance, high-dispersion (multi-hop) -> MUST expand above base_budget
    p_mh = _make_synthetic_pool(rel_conf=0.88, entropy=0.85, dispersion=0.85)
    p_mh.ret_features["ret_top1_prob"] = 0.90
    t_mh, m_mh = dc_uaba_target_budget(p_mh, base_budget=200, cfg=cfg)
    assert m_mh["regime"] == "expand"
    assert t_mh > 200

    # High-relevance, low-dispersion (peaked factoid) -> MUST save tokens below base_budget
    p_peak = _make_synthetic_pool(rel_conf=0.90, entropy=0.05, dispersion=0.05)
    p_peak.ret_features["ret_top1_prob"] = 0.92
    t_peak, m_peak = dc_uaba_target_budget(p_peak, base_budget=200, cfg=cfg)
    assert m_peak["regime"] == "save_peaked"
    assert t_peak < 200


def test_all_selectors_strict_budget_and_differentiation():
    cfg = ExperimentConfig()
    # Peaked top-1 score so DETR stops early unlike TopK
    pool = _make_synthetic_pool(n=10, rerank_scores=[6.0, 0.2, 0.1, 0.0, -0.5, -1.0, -1.5, -2.0, -2.5, -3.0])
    base_budget = 160
    results = {}
    for m in cfg.all_selectors:
        res = run_selector(m, pool, base_budget=base_budget, cfg=cfg)
        assert res.used_tokens <= res.target_budget
        if m in ("TopK", "Greedy", "MMR", "Coverage", "SelectiveContext", "DETR", "DC-UABA-FixedBudget"):
            assert res.used_tokens <= base_budget
        results[m] = res

    # CAR must not collapse to 1 doc on moderate confidence
    pool_car = _make_synthetic_pool(n=10, rerank_scores=[1.5, 1.3, 1.2, 1.0, 0.8, 0.5, 0.2, 0.0, -0.2, -0.5])
    car_res = run_selector("CAR", pool_car, base_budget=180, cfg=cfg)
    assert len(car_res.selected_docs) > 1

    # DETR stops earlier than TopK on peaked scores
    assert len(results["DETR"].selected_docs) < len(results["TopK"].selected_docs)

    # DC-UABA-NoSubmodular must actually differ from DC-UABA on varied chunk costs/similarities
    pool_div = _make_synthetic_pool(n=12, rerank_scores=[3.0, 2.95, 2.9, 2.5, 2.4, 2.0, 1.5, 1.0, 0.5, 0.2, 0.1, 0.0], seed=123)
    res_dc = run_selector("DC-UABA", pool_div, base_budget=160, cfg=cfg)
    res_ns = run_selector("DC-UABA-NoSubmodular", pool_div, base_budget=160, cfg=cfg)
    assert res_dc.selected_indices != res_ns.selected_indices


def test_uaba_orig_not_capped_below_base_budget():
    cfg = ExperimentConfig(max_budget=448)
    pool = _make_synthetic_pool(n=10, entropy=0.75)
    res = run_selector("UABA-Orig", pool, base_budget=512, cfg=cfg)
    assert res.target_budget >= 512

    car_res = run_selector("CAR", pool, base_budget=512, cfg=cfg)
    assert car_res.target_budget <= max(cfg.max_budget, 512)

    # TopK fallback: when every passage exceeds base_budget, TopK trims top-1 instead of returning empty
    long_pool = _make_synthetic_pool(n=3)
    long_pool.chunks = ["word " * 120, "word " * 120, "word " * 120]
    long_pool.chunk_tokens = [120, 120, 120]
    tk_res = run_selector("TopK", long_pool, base_budget=40, cfg=cfg)
    assert len(tk_res.selected_docs) == 1
    assert tk_res.used_tokens <= 40
