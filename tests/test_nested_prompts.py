import numpy as np
import pytest

from uncertainty_rag.pilot.nested import build_nested_context, compute_cross_depth_stability
from uncertainty_rag.retriever import CandidatePool


def _pool(tokens_list):
    n = len(tokens_list)
    return CandidatePool(
        query="Who won?",
        chunks=[f"Passage {i} " + "word " * max(1, t - 2) for i, t in enumerate(tokens_list)],
        chunk_is_gold=[i == 0 for i in range(n)],
        chunk_titles=[f"T{i}" for i in range(n)],
        chunk_tokens=tokens_list,
        query_emb=np.ones(4, dtype=np.float32),
        embeddings=np.ones((n, 4), dtype=np.float32),
        rerank_scores=np.linspace(5.0, 0.0, n).astype(np.float32),
        dense_scores=np.linspace(1.0, 0.1, n).astype(np.float32),
        sparse_scores=np.linspace(3.0, 0.0, n).astype(np.float32),
        combined_scores=np.linspace(1.0, 0.1, n).astype(np.float32),
        ret_features={},
    )


def test_strict_nesting_and_last_only_trimming():
    pool = _pool([100, 120, 150, 200, 100])
    # Update chunk_tokens to match actual token_length
    from uncertainty_rag.token_util import token_length
    pool.chunk_tokens = [token_length(c) for c in pool.chunks]

    c1 = build_nested_context(pool, depth_k=1, max_context_tokens=300)
    c2 = build_nested_context(pool, depth_k=2, max_context_tokens=300)
    c4 = build_nested_context(pool, depth_k=4, max_context_tokens=300)

    # Every full passage included at k1 appears verbatim in the exact same position at k2 > k1
    assert c2.passages[: len(c1.passages)] == c1.passages
    assert c4.passages[: len(c2.passages)] == c2.passages
    assert c4.trimmed_last is True
    assert c4.used_tokens <= 300
    # Passages 0 and 1 MUST be completely untouched (verbatim)
    assert c4.passages[0] == pool.chunks[0]
    assert c4.passages[1] == pool.chunks[1]
    assert len(c4.passages[2]) < len(pool.chunks[2])


def test_cross_depth_stability_features():
    prev = {"prediction": "Paris", "gen_nll": 0.8, "gen_token_entropy": 0.5, "gen_logit_margin": 1.2, "nli_max_entail": 0.3}
    curr_same = {"prediction": "Paris", "gen_nll": 0.2, "gen_token_entropy": 0.1, "gen_logit_margin": 3.5, "nli_max_entail": 0.9}
    s0 = compute_cross_depth_stability(None, prev)
    assert s0["stab_has_prev"] == 0.0

    s1 = compute_cross_depth_stability(prev, curr_same, np.array([1.0, 0.0]), np.array([1.0, 0.0]))
    assert s1["stab_has_prev"] == 1.0
    assert s1["stab_exact"] == 1.0
    assert s1["stab_f1"] == 1.0
    assert s1["stab_embed_cos"] == pytest.approx(1.0)
    assert s1["stab_nll_delta"] == pytest.approx(-0.6)
    assert s1["stab_entail_delta"] == pytest.approx(0.6)
    assert s1["stab_abstain_flip"] == 0.0

    curr_flip = {"prediction": "unknown", "gen_nll": 0.1, "gen_token_entropy": 0.1, "gen_logit_margin": 2.0, "nli_max_entail": 0.0}
    s2 = compute_cross_depth_stability(prev, curr_flip)
    assert s2["stab_exact"] == 0.0
    assert s2["stab_abstain_flip"] == 1.0


def test_causal_stability_grounding_interactions_exclude_abstentions():
    prev = {"prediction": "Paris", "nli_max_entail": 0.4}
    # depth_idx == 0 -> all 0
    s0 = compute_cross_depth_stability(None, prev)
    assert s0["stab_x_entail"] == 0.0
    assert s0["stab_x_ungrounded"] == 0.0
    assert s0["flipped_x_ungrounded"] == 0.0

    # Evidence-locked convergence (same answer, high entail, non-abstaining)
    sc = compute_cross_depth_stability(prev, {"prediction": "Paris", "nli_max_entail": 0.9})
    assert sc["stab_x_entail"] == pytest.approx(0.9)
    assert sc["stab_x_ungrounded"] == pytest.approx(0.1)
    assert sc["flipped_x_ungrounded"] == 0.0

    # Parametric lock-in candidate (same answer, low entail, non-abstaining)
    sl = compute_cross_depth_stability(prev, {"prediction": "Paris", "nli_max_entail": 0.1})
    assert sl["stab_x_entail"] == pytest.approx(0.1)
    assert sl["stab_x_ungrounded"] == pytest.approx(0.9)
    assert sl["flipped_x_ungrounded"] == 0.0

    # Distractor fragility (flipped answer, low entail, non-abstaining)
    sf = compute_cross_depth_stability(prev, {"prediction": "Lyon", "nli_max_entail": 0.15})
    assert sf["stab_x_entail"] == 0.0
    assert sf["stab_x_ungrounded"] == 0.0
    assert sf["flipped_x_ungrounded"] == pytest.approx(0.85)

    # Abstention ("unknown") MUST zero out ALL three interaction terms even when repeated!
    sa = compute_cross_depth_stability({"prediction": "unknown", "nli_max_entail": 0.0}, {"prediction": "unknown", "nli_max_entail": 0.0})
    assert sa["stab_exact"] == 1.0
    assert sa["stab_x_entail"] == 0.0
    assert sa["stab_x_ungrounded"] == 0.0
    assert sa["flipped_x_ungrounded"] == 0.0
