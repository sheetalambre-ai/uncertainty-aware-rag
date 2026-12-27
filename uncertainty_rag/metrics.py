"""Rigorous QA, retrieval provenance, calibration, selective prediction, and paired statistics."""

from __future__ import annotations

import math
import re
import string
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

ABSTENTION_STRINGS = {
    "unknown",
    "unanswerable",
    "unclear",
    "not found",
    "insufficient information",
    "insufficient context",
    "cannot determine",
    "cannot be determined",
    "not enough information",
    "i do not know",
    "i don t know",
    "no answer",
    "none",
}

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PREFIX_RE = re.compile(r"^(?:the answer is|answer|final answer)\s*[:\-]?\s*", re.IGNORECASE)


def normalize_answer(text: Optional[str]) -> str:
    """Standard SQuAD-style normalization with light leading-prefix cleanup."""
    if text is None:
        return ""
    s = str(text).strip().lower()
    s = _PREFIX_RE.sub("", s)
    s = "".join(ch if ch not in string.punctuation else " " for ch in s)
    s = _ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def is_abstention(text: Optional[str]) -> bool:
    norm = normalize_answer(text)
    if not norm:
        return True
    if norm in ABSTENTION_STRINGS:
        return True
    return any(
        norm.startswith(p)
        for p in (
            "unknown",
            "cannot determine",
            "insufficient information",
            "not enough information",
            "not mentioned in the context",
            "not stated in the context",
        )
    )


def _single_em(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def _single_f1(prediction: str, gold: str) -> float:
    pred_norm = normalize_answer(prediction)
    gold_norm = normalize_answer(gold)
    if pred_norm in ABSTENTION_STRINGS or not pred_norm:
        return 1.0 if (gold_norm in ABSTENTION_STRINGS or not gold_norm) else 0.0
    if gold_norm in ABSTENTION_STRINGS or not gold_norm:
        return 0.0
    pred_toks = pred_norm.split()
    gold_toks = gold_norm.split()
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pred_toks)
    rec = num_same / len(gold_toks)
    return float(2.0 * prec * rec / (prec + rec))


def _single_rouge_l(prediction: str, gold: str) -> float:
    pred_toks = normalize_answer(prediction).split()
    gold_toks = normalize_answer(gold).split()
    if not pred_toks or not gold_toks:
        return 0.0
    m, n = len(pred_toks), len(gold_toks)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        pi = pred_toks[i - 1]
        for j in range(1, n + 1):
            if pi == gold_toks[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    lcs = prev[n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return float(2.0 * prec * rec / (prec + rec))


def exact_match_score(
    prediction: str,
    ground_truth: Union[str, Sequence[str]],
    is_answerable: bool = True,
) -> float:
    """Multi-reference EM with proper SQuAD v2 unanswerable scoring."""
    if not is_answerable:
        return 1.0 if is_abstention(prediction) else 0.0
    if isinstance(ground_truth, str):
        golds = [ground_truth]
    else:
        golds = list(ground_truth)
    if not golds:
        return 1.0 if is_abstention(prediction) else 0.0
    if is_abstention(prediction):
        return 0.0
    return max(_single_em(prediction, g) for g in golds)


def f1_score(
    prediction: str,
    ground_truth: Union[str, Sequence[str]],
    is_answerable: bool = True,
) -> float:
    """Multi-reference token F1 with proper SQuAD v2 unanswerable scoring."""
    if not is_answerable:
        return 1.0 if is_abstention(prediction) else 0.0
    if isinstance(ground_truth, str):
        golds = [ground_truth]
    else:
        golds = list(ground_truth)
    if not golds:
        return 1.0 if is_abstention(prediction) else 0.0
    if is_abstention(prediction):
        return 0.0
    return max(_single_f1(prediction, g) for g in golds)


def rouge_l_score(
    prediction: str,
    ground_truth: Union[str, Sequence[str]],
    is_answerable: bool = True,
) -> float:
    if not is_answerable:
        return 1.0 if is_abstention(prediction) else 0.0
    if isinstance(ground_truth, str):
        golds = [ground_truth]
    else:
        golds = list(ground_truth)
    if not golds:
        return 1.0 if is_abstention(prediction) else 0.0
    if is_abstention(prediction):
        return 0.0
    return max(_single_rouge_l(prediction, g) for g in golds)


def attribution_token_precision(prediction: str, selected_docs: Sequence[str]) -> float:
    """Lexical attribution precision of prediction tokens against selected context."""
    if is_abstention(prediction) or not selected_docs:
        return 1.0 if is_abstention(prediction) else 0.0
    pred_toks = set(normalize_answer(prediction).split())
    if not pred_toks:
        return 0.0
    ctx_toks = set(normalize_answer(" ".join(selected_docs)).split())
    return float(len(pred_toks & ctx_toks) / len(pred_toks))


# ---------------------------------------------------------------------------
# True Provenance-Based Retrieval Metrics (fixes legacy single-token bug)
# ---------------------------------------------------------------------------

def gold_recall_at_k(selected_is_gold: Sequence[bool]) -> float:
    """1.0 if at least one selected chunk originates from a gold supporting passage."""
    return 1.0 if any(selected_is_gold) else 0.0


def gold_mrr(selected_is_gold: Sequence[bool]) -> float:
    """Reciprocal rank of the first selected chunk from a gold supporting passage."""
    for i, flag in enumerate(selected_is_gold):
        if flag:
            return 1.0 / (i + 1.0)
    return 0.0


def gold_ndcg(selected_is_gold: Sequence[bool], num_gold_total: Optional[int] = None) -> float:
    """Binary NDCG computed strictly over gold chunk provenance flags."""
    if not selected_is_gold:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 2.0) for i, flag in enumerate(selected_is_gold) if flag)
    n_rel = sum(1 for flag in selected_is_gold if flag)
    if num_gold_total is not None:
        n_rel = max(n_rel, int(num_gold_total))
    if n_rel == 0:
        return 0.0
    # Ideal DCG caps at len(selected_is_gold)
    idcg = sum(1.0 / math.log2(i + 2.0) for i in range(min(n_rel, len(selected_is_gold))))
    return float(dcg / idcg) if idcg > 0 else 0.0


def multihop_title_recall(
    selected_titles: Sequence[str],
    gold_titles: Sequence[str],
) -> Tuple[float, float]:
    """Return (fraction_of_gold_titles_covered, all_gold_titles_covered_binary)."""
    if not gold_titles:
        return 0.0, 0.0
    gold_set = set(gold_titles)
    sel_set = set(selected_titles)
    hit = len(gold_set & sel_set)
    frac = hit / len(gold_set)
    return float(frac), float(hit == len(gold_set))


# ---------------------------------------------------------------------------
# Calibration & Selective Prediction Metrics
# ---------------------------------------------------------------------------

def brier_score(confidences: Sequence[float], correctness: Sequence[float]) -> float:
    c = np.clip(np.asarray(confidences, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(correctness, dtype=np.float64)
    if len(c) == 0:
        return float("nan")
    return float(np.mean((c - y) ** 2))


def ece_score(
    confidences: Sequence[float],
    correctness: Sequence[float],
    n_bins: int = 10,
) -> float:
    """Equal-width Expected Calibration Error (ECE)."""
    c = np.clip(np.asarray(confidences, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(correctness, dtype=np.float64)
    n = len(c)
    if n == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (c >= lo) & (c <= hi)
        else:
            mask = (c >= lo) & (c < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(c[mask].mean()) - float(y[mask].mean()))
    return float(ece)


def adaptive_ece_score(
    confidences: Sequence[float],
    correctness: Sequence[float],
    n_bins: int = 10,
) -> float:
    """Equal-mass (quantile-binned) Expected Calibration Error."""
    c = np.clip(np.asarray(confidences, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(correctness, dtype=np.float64)
    n = len(c)
    if n == 0:
        return float("nan")
    order = np.argsort(c)
    c_sorted, y_sorted = c[order], y[order]
    splits = np.array_split(np.arange(n), min(n_bins, n))
    ece = 0.0
    for idx in splits:
        if len(idx) == 0:
            continue
        ece += (len(idx) / n) * abs(float(c_sorted[idx].mean()) - float(y_sorted[idx].mean()))
    return float(ece)


def auroc_score(risks: Sequence[float], errors: Sequence[float]) -> float:
    r = np.asarray(risks, dtype=np.float64)
    e = np.asarray(errors, dtype=np.float64)
    if len(np.unique(e)) < 2:
        return float("nan")
    return float(roc_auc_score(e, r))


def auprc_score(risks: Sequence[float], errors: Sequence[float]) -> float:
    r = np.asarray(risks, dtype=np.float64)
    e = np.asarray(errors, dtype=np.float64)
    if len(np.unique(e)) < 2:
        return float("nan")
    return float(average_precision_score(e, r))


def risk_coverage_curve(
    risks: Sequence[float],
    losses: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return sorted (coverages, selective_risks) ordered from lowest to highest risk."""
    r = np.asarray(risks, dtype=np.float64)
    l = np.asarray(losses, dtype=np.float64)
    n = len(r)
    if n == 0:
        return np.array([]), np.array([])
    # Deterministic tie-breaking: sort by risk, then average tied prefix losses via random/stable?
    # Better: use stable sort and note ties if any.
    order = np.argsort(r, kind="mergesort")
    l_sorted = l[order]
    cum_loss = np.cumsum(l_sorted)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    coverages = ranks / n
    sel_risks = cum_loss / ranks
    return coverages, sel_risks


def aurc_score(risks: Sequence[float], losses: Sequence[float]) -> float:
    """Area Under the Risk-Coverage curve (lower is better)."""
    cov, sr = risk_coverage_curve(risks, losses)
    if len(cov) == 0:
        return float("nan")
    return float(np.mean(sr))


def excess_aurc_score(risks: Sequence[float], losses: Sequence[float]) -> float:
    """E-AURC = AURC - AURC_oracle (lower is better; 0 for optimal ordering)."""
    actual = aurc_score(risks, losses)
    oracle = aurc_score(losses, losses)
    if math.isnan(actual) or math.isnan(oracle):
        return float("nan")
    return float(max(0.0, actual - oracle))


def selective_risk_at_coverage(
    risks: Sequence[float],
    losses: Sequence[float],
    target_coverage: float,
) -> float:
    cov, sr = risk_coverage_curve(risks, losses)
    if len(cov) == 0:
        return float("nan")
    idx = int(np.searchsorted(cov, target_coverage, side="left"))
    idx = min(max(idx, 0), len(sr) - 1)
    return float(sr[idx])


# ---------------------------------------------------------------------------
# Paired Statistical Significance & Multiple-Comparison Correction
# ---------------------------------------------------------------------------

def paired_cohens_dz(x: Sequence[float], y: Sequence[float]) -> float:
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    if len(diff) < 2:
        return 0.0
    sd = float(np.std(diff, ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float(np.mean(diff) / sd)


def paired_bootstrap_ci(
    x: Sequence[float],
    y: Sequence[float],
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float]:
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    n = len(diff)
    if n == 0:
        return float("nan"), float("nan")
    if n == 1:
        v = float(diff[0])
        return v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    return float(np.quantile(boot_means, alpha)), float(np.quantile(boot_means, 1.0 - alpha))


def paired_permutation_pvalue(
    x: Sequence[float],
    y: Sequence[float],
    n_perm: int = 5000,
    seed: int = 42,
) -> float:
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    n = len(diff)
    if n == 0:
        return 1.0
    obs = abs(float(np.mean(diff)))
    if obs <= 1e-15:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n))
    perm_means = np.abs((signs * diff[None, :]).mean(axis=1))
    return float((np.sum(perm_means >= obs - 1e-15) + 1.0) / (n_perm + 1.0))


def paired_comparison(
    x: Sequence[float],
    y: Sequence[float],
    n_boot: int = 2000,
    n_perm: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired statistical comparison of x minus y over matched query IDs."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if len(xa) != len(ya):
        raise ValueError(f"Paired arrays must have equal length, got {len(xa)} vs {len(ya)}")
    diff = xa - ya
    mean_diff = float(np.mean(diff)) if len(diff) else float("nan")
    ci_lo, ci_hi = paired_bootstrap_ci(xa, ya, n_boot=n_boot, seed=seed)
    p_perm = paired_permutation_pvalue(xa, ya, n_perm=n_perm, seed=seed)
    if len(diff) < 2 or np.allclose(diff, 0.0):
        p_wilcox = 1.0
    else:
        try:
            _, p_wilcox = wilcoxon(xa, ya, zero_method="wilcox")
            p_wilcox = float(p_wilcox)
        except ValueError:
            p_wilcox = 1.0
    dz = paired_cohens_dz(xa, ya)
    return {
        "n": int(len(diff)),
        "mean_x": float(np.mean(xa)) if len(xa) else float("nan"),
        "mean_y": float(np.mean(ya)) if len(ya) else float("nan"),
        "mean_diff": mean_diff,
        "ci_lower": ci_lo,
        "ci_upper": ci_hi,
        "p_wilcoxon": p_wilcox,
        "p_permutation": p_perm,
        "cohens_dz": dz,
    }


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni family-wise error rate adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda t: t[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def cluster_paired_comparison(
    x: Sequence[float],
    y: Sequence[float],
    cluster_ids: Sequence[str],
    n_boot: int = 2000,
    n_perm: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """Cluster-level paired comparison aggregating within clusters before resampling/testing.

    Prevents pseudo-replication when multiple questions share a Wikipedia article (e.g., SQuAD v2).
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    cids = list(cluster_ids)
    if not (len(xa) == len(ya) == len(cids)):
        raise ValueError("x, y, and cluster_ids must have equal length.")

    # Compute per-cluster mean differences (each cluster = 1 independent unit)
    cluster_diffs: Dict[str, List[float]] = {}
    cluster_xs: Dict[str, List[float]] = {}
    cluster_ys: Dict[str, List[float]] = {}
    for xi, yi, ci in zip(xa, ya, cids):
        cluster_diffs.setdefault(ci, []).append(float(xi - yi))
        cluster_xs.setdefault(ci, []).append(float(xi))
        cluster_ys.setdefault(ci, []).append(float(yi))

    keys = sorted(cluster_diffs.keys())
    cx = np.array([np.mean(cluster_xs[k]) for k in keys], dtype=np.float64)
    cy = np.array([np.mean(cluster_ys[k]) for k in keys], dtype=np.float64)

    res = paired_comparison(cx, cy, n_boot=n_boot, n_perm=n_perm, seed=seed)
    res["n_questions"] = int(len(xa))
    res["n_clusters"] = int(len(keys))
    res["q_mean_x"] = float(np.mean(xa)) if len(xa) else float("nan")
    res["q_mean_y"] = float(np.mean(ya)) if len(ya) else float("nan")
    res["q_mean_diff"] = float(np.mean(xa - ya)) if len(xa) else float("nan")
    return res
