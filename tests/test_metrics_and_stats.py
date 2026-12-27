import math
import numpy as np

from uncertainty_rag.metrics import (
    adaptive_ece_score,
    auprc_score,
    auroc_score,
    aurc_score,
    brier_score,
    ece_score,
    exact_match_score,
    excess_aurc_score,
    f1_score,
    gold_mrr,
    gold_ndcg,
    gold_recall_at_k,
    holm_bonferroni_adjust,
    is_abstention,
    multihop_title_recall,
    paired_comparison,
    rouge_l_score,
)


def test_multireference_and_unanswerable_scoring():
    assert exact_match_score("The Eiffel Tower", ["Eiffel Tower", "Tour Eiffel"]) == 1.0
    assert f1_score("Paris, France", ["Paris", "Lyon"]) == pytest_approx(2 * (1 / 2) * (1 / 1) / (1.5))
    assert rouge_l_score("John Ford", ["John Ford"]) == 1.0

    # SQuAD v2 unanswerable
    assert is_abstention("unknown")
    assert is_abstention("Insufficient information in the context.")
    assert exact_match_score("unknown", ["unknown"], is_answerable=False) == 1.0
    assert f1_score("Paris", ["unknown"], is_answerable=False) == 0.0
    assert f1_score("unknown", ["Paris"], is_answerable=True) == 0.0


def pytest_approx(val, tol=1e-6):
    import pytest
    return pytest.approx(val, abs=tol)


def test_true_gold_provenance_metrics():
    # Single-token overlap bug no longer triggers recall=1.0 when is_gold=False
    assert gold_recall_at_k([False, False, False]) == 0.0
    assert gold_recall_at_k([False, True, False]) == 1.0
    assert gold_mrr([False, True, False]) == pytest_approx(0.5)
    assert gold_ndcg([True, False], num_gold_total=1) == pytest_approx(1.0)
    assert gold_ndcg([False, True], num_gold_total=1) == pytest_approx(1.0 / math.log2(3.0))

    frac, full = multihop_title_recall(["A", "C"], ["A", "B"])
    assert frac == pytest_approx(0.5)
    assert full == 0.0
    frac2, full2 = multihop_title_recall(["B", "A", "C"], ["A", "B"])
    assert frac2 == pytest_approx(1.0)
    assert full2 == 1.0


def test_calibration_and_selective_metrics():
    conf = np.array([0.9, 0.8, 0.2, 0.1])
    corr = np.array([1.0, 1.0, 0.0, 0.0])
    risk = 1.0 - conf
    err = 1.0 - corr
    assert auroc_score(risk, err) == pytest_approx(1.0)
    assert auprc_score(risk, err) == pytest_approx(1.0)
    assert brier_score(conf, corr) < 0.03
    assert ece_score(conf, corr, n_bins=5) < 0.2
    assert adaptive_ece_score(conf, corr, n_bins=2) < 0.2
    assert excess_aurc_score(risk, err) == pytest_approx(0.0)
    assert aurc_score(risk, err) < aurc_score(1.0 - risk, err)


def test_paired_stats_and_holm_bonferroni():
    rng = np.random.default_rng(0)
    x = rng.normal(0.5, 0.2, size=80)
    y = x - 0.12 + rng.normal(0.0, 0.05, size=80)
    res = paired_comparison(x, y, n_boot=500, n_perm=1000, seed=42)
    assert res["mean_diff"] > 0.08
    assert res["ci_lower"] > 0.0
    assert res["p_wilcoxon"] < 1e-5
    assert res["p_permutation"] < 0.01
    assert res["cohens_dz"] > 1.0

    adj = holm_bonferroni_adjust([0.005, 0.02, 0.04, 0.5])
    assert adj[0] == pytest_approx(0.02)
    assert adj[1] == pytest_approx(0.06)
    assert adj[2] == pytest_approx(0.08)
    assert adj[3] == pytest_approx(0.5)
