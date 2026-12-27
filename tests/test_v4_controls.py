"""Regression tests for the v4 bug fixes and the matched-perturbation helpers."""
import numpy as np
import pytest

from uncertainty_rag.pilot.calibration import selective_risk_control_threshold
from uncertainty_rag.controls import (
    agreement, auroc, cluster_bootstrap, control_orders, qa_f1, squad_normalize, stratified_auroc,
)
from uncertainty_rag.generator import _extract_token_stats, finalize_prediction


def test_boolean_answer_matches_whole_word():
    assert finalize_prediction("Not enough information", "boolean") == "unknown"
    assert finalize_prediction("No, it is not.", "boolean") == "no"
    assert finalize_prediction("Yes.", "boolean") == "yes"
    assert finalize_prediction("", "factoid") == "unknown"


def test_nan_logits_fail_loudly():
    import torch

    with pytest.raises(FloatingPointError):
        _extract_token_stats([torch.tensor([0.0, float("nan"), 1.0])], [2])


def test_nli_reads_every_passage(monkeypatch):
    from uncertainty_rag.grounding import NLIGrounder

    g = NLIGrounder("dummy")

    def fake(pairs):
        p = np.array([[0.9, 0.1, 0.0] if prem == "gold" else [0.1, 0.9, 0.0] for prem, _ in pairs])
        return p, np.ones(len(pairs))

    monkeypatch.setattr(g, "_score_pairs_with_latency", fake)
    # The only supporting passage is at rank 4: invisible to the old docs[:2] window.
    res = g.score_batch([("q", "Paris", ["a", "b", "c", "gold"])])[0]
    assert res["nli_max_entail"] == pytest.approx(0.9)


def test_sgr_threshold_is_valid_under_linear_scan():
    """A useless score with 20% error must rarely be certified at alpha = 0.15."""
    rng = np.random.default_rng(0)
    bad = 0
    for _ in range(200):
        lam = selective_risk_control_threshold(rng.random(100), rng.random(100) < 0.2, 0.15, 0.05)
        bad += np.isfinite(lam)
    assert bad / 200 <= 0.05


def test_official_normalisation_and_scoring():
    assert squad_normalize("The U.S.") == "us"
    assert qa_f1("unknown", [], False) == 1.0
    assert qa_f1("Paris", [], False) == 0.0
    assert qa_f1("unknown", ["Paris"], True) == 0.0
    assert qa_f1("in Paris", ["Paris", "Lyon"], True) == pytest.approx(2 / 3)


def test_agreement_handles_abstention():
    assert agreement("unknown", "not enough information") == 1.0
    assert agreement("unknown", "Paris") == 0.0
    assert agreement("the Paris", "paris") == 1.0


def test_control_orders_are_matched():
    subs, perms = control_orders(6, [1, 2, 4], 3, np.random.default_rng(1))
    assert [len(s) for s in subs] == [1, 2, 4]
    assert set(subs[0]) <= set(subs[1]) <= set(subs[2])
    assert all(s == sorted(s) for s in subs)
    assert len({tuple(p) for p in perms}) == 3
    assert all(sorted(p) == list(range(6)) and p != list(range(6)) for p in perms)


def test_auroc_matches_sklearn_and_strata_block_base_rates():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(3)
    y = rng.random(300) < 0.4
    s = np.round(rng.random(300) + 0.3 * y, 1)
    assert auroc(s, y) == pytest.approx(roc_auc_score(y, s))
    # A score that only encodes the dataset has no within-stratum signal.
    strata = np.repeat([0, 1], 150)
    y2 = np.r_[rng.random(150) < 0.1, rng.random(150) < 0.9]
    assert auroc(strata.astype(float), y2) > 0.8
    assert stratified_auroc(strata.astype(float), y2, strata) == pytest.approx(0.5)


def test_cluster_bootstrap_is_paired():
    rng = np.random.default_rng(4)
    y = rng.random(200) < 0.5
    s = rng.random(200)
    b = cluster_bootstrap({"a": s, "b": s.copy()}, y, np.zeros(200), np.arange(200) // 4, n_boot=50)
    assert np.allclose(b["a"], b["b"])


def test_batched_token_stats_match_scalar_version():
    import torch
    from uncertainty_rag.generator import _batch_token_stats

    torch.manual_seed(0)
    steps = [torch.randn(3, 11) * 4 for _ in range(5)]
    ids = [[1, 2, 3, 4, 5], [7, 8], []]
    got = _batch_token_stats(steps, ids)
    for b in range(3):
        want = _extract_token_stats([s[b] for s in steps], ids[b])
        assert got[b] == pytest.approx(want, rel=1e-5)


def test_clopper_pearson_solves_binomial_equation():
    from scipy.stats import binom
    from uncertainty_rag.pilot.calibration import clopper_pearson_upper

    for k, n in [(0, 10), (3, 40), (17, 60)]:
        assert binom.cdf(k, n, clopper_pearson_upper(k, n, 0.05)) == pytest.approx(0.05, rel=1e-6)


def test_length_aware_batches_cover_all_and_respect_cost():
    from uncertainty_rag.generator import length_aware_batches

    lens = [1500, 100, 700, 90, 1400, 710, 5000]
    b = length_aware_batches(lens, max_size=3, max_cost=3000)
    assert sorted(i for x in b for i in x) == list(range(len(lens)))
    for x in b:
        assert len(x) <= 3
        assert len(x) == 1 or len(x) * max(lens[i] for i in x) <= 3000
