"""Pure helpers for the v4 matched-perturbation study (no model or I/O dependencies)."""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata

from uncertainty_rag.metrics import is_abstention

_ARTICLES = re.compile(r"\b(a|an|the)\b")


def squad_normalize(text: str) -> str:
    """Official SQuAD normalisation: punctuation is deleted, not replaced by a space."""
    s = "".join(ch for ch in str(text).lower() if ch not in string.punctuation)
    return " ".join(_ARTICLES.sub(" ", s).split())


def token_f1(a: str, b: str) -> float:
    x, y = squad_normalize(a).split(), squad_normalize(b).split()
    if not x or not y:
        return float(x == y)
    same = sum((Counter(x) & Counter(y)).values())
    return 0.0 if same == 0 else 2.0 * same / (len(x) + len(y))


def qa_f1(pred: str, golds: Sequence[str], answerable: bool) -> float:
    if not answerable:
        return float(is_abstention(pred))
    return 0.0 if is_abstention(pred) else max(token_f1(pred, g) for g in golds)


def agreement(a: str, b: str, soft: bool = True) -> float:
    """Answer agreement. Two abstentions agree; an abstention never agrees with an answer."""
    aa, ab = is_abstention(a), is_abstention(b)
    if aa or ab:
        return float(aa and ab)
    return token_f1(a, b) if soft else float(squad_normalize(a) == squad_normalize(b))


def control_orders(
    k: int, sizes: Sequence[int], n_perm: int, rng: np.random.Generator
) -> Tuple[List[List[int]], List[List[int]]]:
    """Return (random nested subsets of `sizes`, `n_perm` distinct non-identity permutations).

    Subsets are nested inside each other and keep rank order, so they differ from the
    nested-prefix condition only in WHICH passages are shown, not in how many or how ordered.
    """
    pi = rng.permutation(k)
    subsets = [sorted(int(i) for i in pi[:s]) for s in sizes]
    perms: List[List[int]] = []
    while len(perms) < n_perm:
        p = [int(i) for i in rng.permutation(k)]
        if p != list(range(k)) and p not in perms:
            perms.append(p)
    return subsets, perms


def auroc(score: np.ndarray, y: np.ndarray) -> float:
    """Tie-aware AUROC; `score` should be higher when y = 1."""
    y = np.asarray(y, dtype=bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def stratified_auroc(score: np.ndarray, y: np.ndarray, strata: np.ndarray) -> float:
    """Mean within-stratum AUROC, so between-dataset base rates cannot create signal."""
    vals = [auroc(score[strata == s], y[strata == s]) for s in np.unique(strata)]
    return float(np.mean(vals))


def cluster_bootstrap(
    scores: Dict[str, np.ndarray],
    y: np.ndarray,
    strata: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Paired bootstrap of stratified AUROC, resampling clusters within each stratum."""
    rng = np.random.default_rng(seed)
    groups = {
        s: [np.flatnonzero((strata == s) & (clusters == c)) for c in np.unique(clusters[strata == s])]
        for s in np.unique(strata)
    }
    out = {name: np.full(n_boot, np.nan) for name in scores}
    for b in range(n_boot):
        idx = np.concatenate(
            [g[j] for g in groups.values() for j in rng.integers(0, len(g), len(g))]
        )
        for name, s in scores.items():
            out[name][b] = stratified_auroc(s[idx], y[idx], strata[idx])
    return out
