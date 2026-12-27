"""Tri-Factor Decomposed UQ Fusion, Split Conformal Risk Control (CRC), and Selective Risk Control (SGR).

References:
  - Angelopoulos et al. (2024), Conformal Risk Control (ICLR 2024).
  - Geifman & El-Yaniv (2017), Selective Classification for Deep Neural Networks (NeurIPS 2017).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from uncertainty_rag.metrics import (
    adaptive_ece_score,
    auprc_score,
    auroc_score,
    aurc_score,
    brier_score,
    ece_score,
    excess_aurc_score,
    selective_risk_at_coverage,
)

RET_FEATURES = [
    "ret_top1_logit",
    "ret_top1_prob",
    "ret_top2_prob",
    "ret_logit_margin",
    "ret_prob_margin",
    "ret_z_score",
    "ret_rel_conf",
    "ret_entropy",
    "ret_gini",
    "ret_rw_entropy",
    "ret_sd_spearman",
    "ret_emb_consistency",
    "ret_top5_dispersion",
    "ret_score_std",
]

GEN_FEATURES = [
    "gen_nll",
    "gen_token_entropy",
    "gen_max_entropy",
    "gen_min_prob",
    "gen_logit_margin",
    "gen_num_tokens",
    "gen_abstained",
]

NLI_FEATURES = [
    "nli_max_entail",
    "nli_full_entail",
    "nli_max_contra",
    "nli_mean_neutral",
    "nli_chunk_conflict",
    "span_grounding",
]

FEATURE_GROUPS: Dict[str, List[str]] = {
    "RetrievalOnly": RET_FEATURES,
    "GenerationOnly": GEN_FEATURES,
    "NLIOnly": NLI_FEATURES,
    "RetGen": RET_FEATURES + GEN_FEATURES,
    "RetNLI": RET_FEATURES + NLI_FEATURES,
    "GenNLI": GEN_FEATURES + NLI_FEATURES,
    "TriFactor": RET_FEATURES + GEN_FEATURES + NLI_FEATURES,
}


def build_uq_estimator(model_type: str = "logreg", seed: int = 42):
    """Build a standardized UQ estimator predicting error probability P(error | features)."""
    if model_type == "logreg":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=seed)),
            ]
        )
    if model_type == "mlp":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(32, 16),
                        alpha=1e-2,
                        max_iter=500,
                        early_stopping=False,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if model_type == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMClassifier(
            n_estimators=80,
            max_depth=3,
            num_leaves=7,
            learning_rate=0.05,
            min_child_samples=10,
            subsample_for_bin=200,
            reg_lambda=1.0,
            random_state=seed,
            verbose=-1,
        )
    raise ValueError(f"Unknown UQ model_type: {model_type}")


def fit_and_predict_risk(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: Sequence[str],
    label_col: str = "error",
    model_type: str = "logreg",
    seed: int = 42,
) -> np.ndarray:
    """Fit error-probability estimator on train_df strictly and return predicted risk on eval_df."""
    cols = [c for c in feature_cols if c in train_df.columns and c in eval_df.columns]
    X_tr = np.nan_to_num(train_df[cols].to_numpy(dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0)
    y_tr = train_df[label_col].to_numpy(dtype=int)
    X_ev = np.nan_to_num(eval_df[cols].to_numpy(dtype=np.float64), nan=0.0, posinf=10.0, neginf=-10.0)

    if len(np.unique(y_tr)) < 2:
        const_p = float(np.mean(y_tr)) if len(y_tr) else 0.5
        return np.full(len(X_ev), const_p, dtype=np.float64)

    clf = build_uq_estimator(model_type=model_type, seed=seed)
    clf.fit(X_tr, y_tr)
    return np.clip(clf.predict_proba(X_ev)[:, 1], 0.0, 1.0)


def evaluate_uq_predictions(
    risks: Sequence[float],
    errors: Sequence[float],
) -> Dict[str, float]:
    """Compute full calibration & selective-prediction metric suite."""
    r = np.clip(np.asarray(risks, dtype=np.float64), 0.0, 1.0)
    e = np.asarray(errors, dtype=np.float64)
    conf = 1.0 - r
    corr = 1.0 - e
    return {
        "auroc": auroc_score(r, e),
        "auprc": auprc_score(r, e),
        "brier": brier_score(conf, corr),
        "ece": ece_score(conf, corr, n_bins=10),
        "adaptive_ece": adaptive_ece_score(conf, corr, n_bins=10),
        "aurc": aurc_score(r, e),
        "e_aurc": excess_aurc_score(r, e),
        "sel_risk_50": selective_risk_at_coverage(r, e, 0.50),
        "sel_risk_70": selective_risk_at_coverage(r, e, 0.70),
        "sel_risk_80": selective_risk_at_coverage(r, e, 0.80),
        "sel_risk_90": selective_risk_at_coverage(r, e, 0.90),
    }


# ---------------------------------------------------------------------------
# Split Conformal Risk Control (CRC) — Angelopoulos et al. (ICLR 2024)
# ---------------------------------------------------------------------------

def conformal_risk_control_threshold(
    cal_risks: Sequence[float],
    cal_losses: Sequence[float],
    alpha: float,
    b_max: float = 1.0,
) -> float:
    """Exact finite-sample Split Conformal Risk Control threshold lambda_hat(alpha).

    Controls marginal risk:
        E[ I(risk(X_new) <= lambda_hat) * loss(X_new) ] <= alpha
    where loss in [0, b_max] and risk is lower for safer predictions.
    """
    r = np.asarray(cal_risks, dtype=np.float64)
    l = np.clip(np.asarray(cal_losses, dtype=np.float64), 0.0, b_max)
    n = len(r)
    if n == 0:
        return -float("inf")

    # Candidate thresholds (always include -inf = abstain on everything)
    candidates = np.unique(r)
    # Search from largest threshold (highest coverage) downward for max coverage satisfying CRC bound
    best_lam = -float("inf")
    for lam in candidates[::-1]:
        emp_sum = float(np.sum(l[r <= lam]))
        finite_sample_risk = (emp_sum + b_max) / (n + 1.0)
        if finite_sample_risk <= alpha + 1e-12:
            best_lam = float(lam)
            break
    return best_lam


def conformal_risk_control_cluster_threshold(
    cal_risks: Sequence[float],
    cal_losses: Sequence[float],
    cal_clusters: Sequence[str],
    alpha: float,
    b_max: float = 1.0,
) -> float:
    """Finite-sample Split CRC over exchangeable clusters (e.g., Wikipedia articles).

    Each unique cluster c contributes bounded non-decreasing risk:
        L_c(lam) = mean_{i in c}[ I(r_i <= lam) * l_i ] in [0, b_max].
    Guarantees E_cluster[ L_{c_new}(lam_hat) ] <= alpha for an exchangeable new cluster.
    """
    r = np.asarray(cal_risks, dtype=np.float64)
    l = np.clip(np.asarray(cal_losses, dtype=np.float64), 0.0, b_max)
    cids = list(cal_clusters)
    if len(r) == 0 or len(cids) != len(r):
        return -float("inf")

    groups: Dict[str, List[int]] = {}
    for idx, cid in enumerate(cids):
        groups.setdefault(str(cid), []).append(idx)
    n_c = len(groups)
    cluster_indices = [np.asarray(v, dtype=int) for v in groups.values()]

    candidates = np.unique(r)
    best_lam = -float("inf")
    for lam in candidates[::-1]:
        emp_cluster_sum = 0.0
        for idxs in cluster_indices:
            emp_cluster_sum += float(np.mean(l[idxs] * (r[idxs] <= lam)))
        finite_sample_risk = (emp_cluster_sum + b_max) / (n_c + 1.0)
        if finite_sample_risk <= alpha + 1e-12:
            best_lam = float(lam)
            break
    return best_lam


def audit_crc_evaluation(
    cal_risks: Sequence[float],
    cal_losses: Sequence[float],
    cal_clusters: Sequence[str],
    test_risks: Sequence[float],
    test_losses: Sequence[float],
    test_clusters: Sequence[str],
    test_final_abstained: Sequence[int],
    test_f1: Sequence[float],
    test_halluc: Sequence[int],
    alpha: float,
    threshold: float,
    mode: str = "question",
    b_max: float = 1.0,
) -> Dict[str, Any]:
    """Explicitly audit CRC marginal guarantee vs conditional selective risk and overall F1."""
    tr = np.asarray(test_risks, dtype=np.float64)
    tl = np.clip(np.asarray(test_losses, dtype=np.float64), 0.0, b_max)
    tc = list(test_clusters)
    accepted = tr <= threshold

    n_cal = len(cal_risks)
    n_cal_clusters = len({str(c) for c in cal_clusters})
    eff_n = n_cal_clusters if mode == "cluster" else n_cal
    min_achievable_alpha = float(b_max / (eff_n + 1.0))
    cal_sufficient = bool(alpha > min_achievable_alpha + 1e-12 and eff_n >= 10)

    crc_accept_rate = float(np.mean(accepted)) if len(tr) else 0.0
    final_coverage = float(1.0 - np.mean(test_final_abstained)) if len(test_final_abstained) else 0.0
    emp_marginal_risk = float(np.mean(tl * accepted)) if len(tr) else float("nan")
    cond_sel_risk = float(np.mean(tl[accepted])) if np.any(accepted) else float("nan")

    # Cluster-level empirical marginal risk on test
    c_groups: Dict[str, List[int]] = {}
    for idx, cid in enumerate(tc):
        c_groups.setdefault(str(cid), []).append(idx)
    if c_groups:
        cluster_marginal_risk = float(
            np.mean([float(np.mean(tl[idxs] * accepted[idxs])) for idxs in c_groups.values()])
        )
    else:
        cluster_marginal_risk = float("nan")

    return {
        "alpha": float(alpha),
        "mode": mode,
        "n_cal": int(n_cal),
        "n_cal_clusters": int(n_cal_clusters),
        "min_achievable_alpha": round(min_achievable_alpha, 4),
        "cal_sufficient": cal_sufficient,
        "threshold": float(threshold),
        "crc_accept_rate": crc_accept_rate,
        "final_coverage": final_coverage,
        "empirical_marginal_risk": emp_marginal_risk,
        "cluster_marginal_risk": cluster_marginal_risk,
        "conditional_selective_risk": cond_sel_risk,
        "marginal_guarantee_held": bool(emp_marginal_risk <= alpha + 1e-12) if not math.isnan(emp_marginal_risk) else False,
        "cluster_guarantee_held": bool(cluster_marginal_risk <= alpha + 1e-12) if not math.isnan(cluster_marginal_risk) else False,
        "overall_f1": float(np.mean(test_f1)) if len(test_f1) else float("nan"),
        "hallucination_rate": float(np.mean(test_halluc)) if len(test_halluc) else float("nan"),
    }


def evaluate_crc_single(
    cal_risks: Sequence[float],
    cal_losses: Sequence[float],
    test_risks: Sequence[float],
    test_losses: Sequence[float],
    alpha: float,
    b_max: float = 1.0,
) -> Dict[str, float]:
    lam = conformal_risk_control_threshold(cal_risks, cal_losses, alpha=alpha, b_max=b_max)
    tr = np.asarray(test_risks, dtype=np.float64)
    tl = np.asarray(test_losses, dtype=np.float64)
    accepted = tr <= lam
    coverage = float(np.mean(accepted)) if len(tr) else 0.0
    # Marginal CRC risk: abstentions contribute 0 loss
    marginal_risk = float(np.mean(tl * accepted)) if len(tr) else 0.0
    cond_risk = float(np.mean(tl[accepted])) if np.any(accepted) else 0.0
    return {
        "alpha": float(alpha),
        "threshold": float(lam),
        "coverage": coverage,
        "marginal_risk": marginal_risk,
        "conditional_risk": cond_risk,
        "violated": float(marginal_risk > alpha + 1e-12),
    }


def evaluate_crc_splits(
    risks: Sequence[float],
    losses: Sequence[float],
    alphas: Sequence[float] = (0.05, 0.10, 0.15, 0.20),
    cal_fraction: float = 0.5,
    n_splits: int = 100,
    seed: int = 42,
) -> List[Dict[str, float]]:
    """Repeated random calibration/test CRC validation across exchangeable splits."""
    r = np.asarray(risks, dtype=np.float64)
    l = np.asarray(losses, dtype=np.float64)
    n = len(r)
    n_cal = max(5, int(round(n * cal_fraction)))
    rng = np.random.default_rng(seed)

    rows: List[Dict[str, float]] = []
    for alpha in alphas:
        covs, m_risks, c_risks, viols = [], [], [], []
        for _ in range(n_splits):
            perm = rng.permutation(n)
            ci, ti = perm[:n_cal], perm[n_cal:]
            res = evaluate_crc_single(r[ci], l[ci], r[ti], l[ti], alpha=float(alpha))
            covs.append(res["coverage"])
            m_risks.append(res["marginal_risk"])
            c_risks.append(res["conditional_risk"])
            viols.append(res["violated"])
        rows.append(
            {
                "alpha": float(alpha),
                "mean_marginal_risk": float(np.mean(m_risks)),
                "std_marginal_risk": float(np.std(m_risks)),
                "violation_rate": float(np.mean(viols)),
                "mean_conditional_risk": float(np.mean(c_risks)),
                "mean_coverage": float(np.mean(covs)),
                "std_coverage": float(np.std(covs)),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Finite-Sample Selective Risk Control (SGR) — Geifman & El-Yaniv (2017)
# ---------------------------------------------------------------------------

def clopper_pearson_upper(k_errors: int, n_accepted: int, delta: float = 0.05) -> float:
    """Exact (1 - delta) upper confidence bound on binomial error probability."""
    if n_accepted <= 0:
        return 1.0
    if k_errors >= n_accepted:
        return 1.0
    # Closed form of the p solving P(Binom(n, p) <= k) = delta.
    return float(beta.ppf(1.0 - delta, k_errors + 1, n_accepted - k_errors))


def selective_risk_control_threshold(
    cal_risks: Sequence[float],
    cal_binary_errors: Sequence[int],
    alpha_sel: float,
    delta: float = 0.05,
) -> float:
    """Threshold with P(E[err | risk <= lam] <= alpha_sel) >= 1 - delta for i.i.d. data.

    Every distinct threshold is scanned, so the Clopper-Pearson bound is Bonferroni-corrected
    by n. (Up to v0.3.1 it divided by log2(n), which is only valid for the binary search of
    Geifman & El-Yaniv, not for this linear scan.)
    """
    r = np.asarray(cal_risks, dtype=np.float64)
    e = np.asarray(cal_binary_errors, dtype=int)
    n = len(r)
    if n == 0:
        return -float("inf")

    order = np.argsort(r, kind="mergesort")
    r_s = r[order]
    e_s = e[order]
    cum_err = np.cumsum(e_s)

    # Search from largest coverage downward; keep threshold where UCB <= alpha_sel
    delta_step = delta / n
    unique_r = np.unique(r_s)
    best_lam = -float("inf")
    for lam in unique_r[::-1]:
        cnt = int(np.searchsorted(r_s, lam, side="right"))
        k_err = int(cum_err[cnt - 1])
        ucb = clopper_pearson_upper(k_err, cnt, delta=delta_step)
        if ucb <= alpha_sel:
            best_lam = float(lam)
            break
    return best_lam
