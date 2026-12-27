"""Bootstrap that repeats the whole regression step in every draw. Used by v4d_analyze.py; validated by v4d_sim.py.

v4 fitted its cross-validated regressions once and resampled the finished out-of-fold predictions. That treats the fitted
coefficients and the random split into folds as known, so the interval misses the part of the sampling error that comes from fitting.
Here each draw resamples clusters, splits the resampled clusters into five new folds and fits every regression again. All copies of a
cluster go to the same fold, so a question never helps to predict its own copy.

Scores that need no fitting get exactly the draws of `controls.cluster_bootstrap` (same seed, same order).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

import v4_analyze as A
from uncertainty_rag.controls import stratified_auroc

FOLDS = 5
CHUNK = 20  # draws solved together


def design(S, cols):
    """Same inputs as v4_analyze.crossfit (features and dataset indicators), globally scaled for a stable solve, plus an intercept."""
    ds = S.dataset.to_numpy()
    X = np.column_stack([S[cols].to_numpy(float)] + [(ds == d).astype(float) for d in np.unique(ds)])
    sd = X.std(0)
    return np.column_stack([(X - X.mean(0)) / np.where(sd > 0, sd, 1), np.ones(len(X))])


def fit_logistic(X, y, W, tol=1e-5, max_iter=50):
    """L2 logistic regression (C = 1) for many weightings of the same rows. Row k of the result equals scikit-learn's
    StandardScaler + LogisticRegression fitted to rows repeated W[k] times: a penalty on standardised slopes is sd^2 on raw ones."""
    n, p = X.shape
    i, j = np.triu_indices(p)
    XX = X[:, i] * X[:, j]
    total = W.sum(1, keepdims=True)
    mean = W @ X / total
    var = W @ (X * X) / total - mean**2
    pen = np.where(var > 1e-12, var, 1.0)
    pen[:, -1] = 0.0
    beta, diag = np.zeros((len(W), p)), np.arange(p)

    def loss(b):
        eta = b @ X.T
        return (W * (np.logaddexp(0, eta) - y * eta)).sum(1) + 0.5 * (pen * b * b).sum(1)

    for _ in range(max_iter):
        q = 1 / (1 + np.exp(-(beta @ X.T)))
        grad = (W * (q - y)) @ X + pen * beta
        H = np.zeros((len(W), p, p))
        H[:, i, j] = H[:, j, i] = (W * q * (1 - q)) @ XX
        H[:, diag, diag] += pen + 1e-10
        step = np.linalg.solve(H, grad[:, :, None])[:, :, 0]
        if np.abs(step).max() < tol:
            return beta - step  # Newton steps shrink quadratically: the error left is about tol squared
        if np.abs(step).max() < 1:
            beta = beta - step
            continue
        now, size = loss(beta), np.ones(len(W))
        for _ in range(30):  # large step: halve it until the loss falls
            bad = loss(beta - size[:, None] * step) > now + 1e-9 * np.abs(now)
            if not bad.any():
                break
            size[bad] /= 2
        beta = beta - size[:, None] * step
    raise FloatingPointError("logistic regression did not converge")


def assign_folds(sizes, rng):
    """GroupKFold's rule: largest cluster first, each into the smallest fold so far; ties in random order."""
    order = rng.permutation(len(sizes))
    order = order[np.argsort(-sizes[order], kind="stable")]
    fold, load = np.zeros(len(sizes), int), [0] * FOLDS
    for g in order:
        f = load.index(min(load))
        fold[g] = f
        load[f] += int(sizes[g])
    return fold


def refit_bootstrap(S, fixed, models, y, n_boot=2000, seed=0):
    """{score: n_boot stratified AUROCs}. `fixed`: score arrays that need no fitting. `models`: {name: regression columns}."""
    st = np.unique(S.dataset.to_numpy(), return_inverse=True)[1]  # integer codes in the same order: same result, faster
    names, cl = np.unique(S.cluster.to_numpy(), return_inverse=True)
    yf = np.asarray(y, float)
    groups = [[np.flatnonzero((st == s) & (cl == c)) for c in np.unique(cl[st == s])] for s in np.unique(st)]
    draw, split = np.random.default_rng(seed), np.random.default_rng([seed, 1])
    X = {m: design(S, c) for m, c in models.items()}
    out = {k: np.full(n_boot, np.nan) for k in [*fixed, *models]}
    for start in range(0, n_boot, CHUNK):
        idx = [np.concatenate([g[j] for g in groups for j in draw.integers(0, len(g), len(g))])
               for _ in range(start, min(start + CHUNK, n_boot))]
        for i, ix in enumerate(idx):
            for k, s in fixed.items():
                out[k][start + i] = stratified_auroc(s[ix], y[ix], st[ix])
        if not models:
            continue
        count = np.array([np.bincount(ix, minlength=len(S)) for ix in idx], float)
        fold = np.array([assign_folds(np.bincount(cl, c, minlength=len(names)), split)[cl] for c in count])
        W = np.concatenate([count * (fold != f) for f in range(FOLDS)])
        for m, x in X.items():
            eta = (fit_logistic(x, yf, W) @ x.T).reshape(FOLDS, len(idx), -1)
            p = np.take_along_axis(eta, fold[None], 0)[0]
            for i, ix in enumerate(idx):
                out[m][start + i] = stratified_auroc(p[i][ix], y[ix], st[ix])
    return out


def normal_interval(est, draws, level=95):
    """Estimate -/+ z x bootstrap standard error."""
    h = norm.ppf(0.5 + level / 200) * np.nanstd(draws, ddof=1)
    return est - h, est + h


def normal_p(est, draws):
    return float(2 * norm.sf(abs(est) / np.nanstd(draws, ddof=1)))


GROUPS = 40  # jackknife groups per dataset (or one per cluster, if there are fewer clusters)
SPLITS = 20  # random fold assignments used to measure split noise


def cross_fit(X, yf, count, fold):
    """Out-of-fold linear scores for several (row weights, fold assignment) pairs: arrays of shape (k, n)."""
    W = np.concatenate([count * (fold != f) for f in range(FOLDS)])
    eta = (fit_logistic(X, yf, W) @ X.T).reshape(FOLDS, len(count), -1)
    return np.take_along_axis(eta, fold[None], 0)[0]


def jackknife(S, fixed, models, y, seed=0):
    """Sampling error of cross-fitted scores without repeated rows. Returns (left_out, splits, where):
    left_out[score]: AUROC with one group of clusters removed and every regression refitted on what remains, folds unchanged;
    splits[score]: AUROC on all rows under SPLITS other random fold assignments; where: the dataset each group was removed from."""
    st = np.unique(S.dataset.to_numpy(), return_inverse=True)[1]
    names, cl = np.unique(S.cluster.to_numpy(), return_inverse=True)
    yf, rng = np.asarray(y, float), np.random.default_rng([seed, 2])
    keep, where = [], []
    for s in np.unique(st):
        own = rng.permutation(np.unique(cl[st == s]))
        for part in np.array_split(own, min(GROUPS, len(own))):
            keep.append(~((st == s) & np.isin(cl, part)))
            where.append(s)
    keep = np.array(keep)
    base = np.zeros(len(S), int)
    for f, (_, te) in enumerate(A.folds(S)):
        base[te] = f
    sizes = np.bincount(cl, minlength=len(names))
    other = np.array([assign_folds(sizes, rng)[cl] for _ in range(SPLITS)])
    left, split = {}, {}
    for k, v in fixed.items():
        left[k] = np.array([stratified_auroc(v[m], y[m], st[m]) for m in keep])
        split[k] = np.full(SPLITS, stratified_auroc(v, y, st))
    for k, cols in models.items():
        X = design(S, cols)
        p = np.concatenate([cross_fit(X, yf, keep[i : i + CHUNK].astype(float), np.tile(base, (len(keep[i : i + CHUNK]), 1))) for i in range(0, len(keep), CHUNK)])
        left[k] = np.array([stratified_auroc(q[m], y[m], st[m]) for q, m in zip(p, keep)])
        split[k] = np.array([stratified_auroc(q, y, st) for q in cross_fit(X, yf, np.ones((SPLITS, len(S))), other)])
    return left, split, np.array(where)


def jackknife_se(left, split, where):
    """(standard error, standard error without split noise). Stratified delete-a-group jackknife plus the variance over fold splits."""
    v = 0.0
    for s in np.unique(where):
        d = left[where == s]
        v += (len(d) - 1) / len(d) * ((d - d.mean()) ** 2).sum()
    return float(np.sqrt(v + split.var(ddof=1))), float(np.sqrt(v))
