"""Simulated studies with known answers, to test the v4d statistics. Uses no model answer: only the study's design (which question belongs
to which dataset and cluster, and how often its random subsets contain the top passage) comes from the real question file.

  python experiments/v4d_sim.py run <scenario> <studies> <draws>        compare all candidate intervals (used to choose the method)
  python experiments/v4d_sim.py validate <scenario> <studies> <draws>   chosen and old method on studies never used for the choice
  python experiments/v4d_sim.py family <scenario> <families>            the protocol's 16 tests with Holm: how often is anything found?
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

import v4_analyze as A
import v4d_stats as T
from uncertainty_rag.controls import cluster_bootstrap, stratified_auroc

STRONG, OUT = A.ROOT / "results" / "v4", A.ROOT / "results" / "v4d_sim"
FEATURES = A.single_depth(6)
SIG = ["nested", "subset", "perm", "sample"]


@lru_cache
def study_design(per_dataset=400):
    by = {}
    for q in A.read_jsonl(STRONG / "questions.jsonl"):
        if q["split"] == "main":
            by.setdefault(q["dataset"], []).append((q["id"], q["dataset"], q["cluster"], sum(0 in s for s in q["subsets"])))
    return pd.DataFrame([r for v in by.values() for r in v[:per_dataset]], columns=["id", "dataset", "cluster", "top_in_subsets"])


def simulate(D, rng, nested=0.0, other=0.0, base=0.8, cluster_sd=0.5, rate=0.45, feature_noise=1.0, link=0.6, mixed=False, parts=False):
    """One study. An error depends on a linear score of the twelve observed features plus a cluster effect. Each signal is the mean of three
    disagree/agree outcomes. `nested` and `other` are what an error adds to the log-odds of disagreement for that signal, given the features.
    nested = 0: nested agreement tells the regression nothing new (H4 is null). nested = other: no signal is better (H1-H3 are null).
    mixed: the messy case. Features are skewed with long tails, and both the features' and the signals' relation to errors differs between
    datasets, while the regression has one slope for all. This is where the choice of training questions matters most."""
    S, n = D.copy(), len(D)
    names, cl = np.unique(S.cluster, return_inverse=True)
    h = rng.normal(size=n)
    F = 0.6 * h[:, None] + feature_noise * rng.normal(size=(n, len(FEATURES)))
    S[FEATURES] = F
    score = F @ np.full(len(FEATURES), 1 / len(FEATURES))
    score = score / np.sqrt(0.36 + feature_noise**2 / len(FEATURES))
    ds = np.unique(S.dataset, return_inverse=True)[1]
    gain = np.ones(n)
    if mixed:
        slopes = np.array([[1.6, -0.4, 0.8], [0.2, 1.4, -0.6], [-0.3, 0.5, 1.5]])  # three blocks of features x three datasets
        blocks = np.array_split(F, 3, axis=1)
        score = sum(b.mean(1) * slopes[i][ds] for i, b in enumerate(blocks))
        score = (score - score.mean()) / score.std()
        S[FEATURES] = np.exp(0.8 * F)
        gain = np.array([0.5, 1.0, 1.5])[ds]
    y = rng.random(n) < 1 / (1 + np.exp(-(np.log(rate / (1 - rate)) + base * score + cluster_sd * rng.normal(size=len(names))[cl])))
    shared = 0.8 * rng.normal(size=n)
    outcomes = {}
    for s in SIG:
        eta = -0.8 + link * score + shared + (nested if s == "nested" else other) * gain * (y - 0.5)
        outcomes[s] = rng.random((3, n)) < 1 / (1 + np.exp(-eta))
        S[f"dis_{s}"] = outcomes[s].mean(0)
    S["error"] = y
    return (S, outcomes) if parts else S


SCENARIOS = {
    # name: (questions per dataset, simulate arguments)
    "null": (400, dict()),
    "signals_equal": (400, dict(nested=1.0, other=1.0)),
    "small": (400, dict(nested=0.5, other=0.2)),
    "large": (400, dict(nested=1.3, other=0.4)),
    "null_n150": (150, dict()),
    "small_n150": (150, dict(nested=0.5, other=0.2)),
    "large_n150": (150, dict(nested=1.3, other=0.4)),
    "null_mixed": (400, dict(mixed=True, link=0.0)),  # link = 0, or agreement would help a regression that has the wrong shape
    "small_mixed": (400, dict(nested=0.5, other=0.2, mixed=True)),
    "large_mixed": (400, dict(nested=1.0, other=0.3, mixed=True)),
    "null_noisy": (400, dict(base=0.3, cluster_sd=1.0, feature_noise=2.5)),
    "large_noisy": (400, dict(nested=1.3, other=0.4, base=0.3, cluster_sd=1.0, feature_noise=2.5)),
    "null_strong_base": (400, dict(base=1.8, rate=0.25)),
    "small_strong_base": (400, dict(nested=0.5, other=0.2, base=1.8, rate=0.25)),
}


def study(args):
    """Estimates, and every candidate interval, for H1 (no fitting) and H4 (regression gain)."""
    name, seed, B, jack = args
    per, kw = SCENARIOS[name]
    S = simulate(study_design(per), np.random.default_rng([seed, sum(map(ord, name))]), **kw)
    y, st, cl = S.error.to_numpy(), S.dataset.to_numpy(), S.cluster.to_numpy()
    raw = {s: S[f"dis_{s}"].to_numpy() for s in ("nested", "subset")}
    cols = {"LR": FEATURES, "LR+nested": FEATURES + ["dis_nested"]}
    fit = {m: A.crossfit(S, c, y) for m, c in cols.items()}
    f = lambda v: stratified_auroc(v, y, st)
    h1, h4 = f(raw["nested"]) - f(raw["subset"]), f(fit["LR+nested"]) - f(fit["LR"])
    row = dict(scenario=name, seed=seed, h1=h1, h4=h4, lr=f(fit["LR"]))
    if not B:
        return row
    old = cluster_bootstrap(raw | fit, y, np.unique(st, return_inverse=True)[1], cl, B)
    new = T.refit_bootstrap(S, raw, cols, y, B)
    assert all((old[k] == new[k]).all() for k in raw)
    d1, d4o, d4n = old["nested"] - old["subset"], old["LR+nested"] - old["LR"], new["LR+nested"] - new["LR"]
    row |= dict(h1_sd=d1.std(ddof=1), h4_sd_fixed=d4o.std(ddof=1), h4_sd_refit=d4n.std(ddof=1), h4_refit_mean=d4n.mean())
    for k, d, e in (("h1_pct", d1, h1), ("h4_fixed_pct", d4o, h4), ("h4_refit_pct", d4n, h4)):
        row[k + "_lo"], row[k + "_hi"] = A.ci(d)
        row[k.replace("pct", "norm") + "_lo"], row[k.replace("pct", "norm") + "_hi"] = T.normal_interval(e, d)
    if jack:
        left, split, where = T.jackknife(S, {}, cols, y)
        se, se0 = T.jackknife_se(left["LR+nested"] - left["LR"], split["LR+nested"] - split["LR"], where)
        row |= dict(h4_sd_jack=se, h4_sd_jack_nosplit=se0, h4_split_mean=(split["LR+nested"] - split["LR"]).mean(),
                    h4_jack_lo=h4 - 1.96 * se, h4_jack_hi=h4 + 1.96 * se, h4_jacknosplit_lo=h4 - 1.96 * se0, h4_jacknosplit_hi=h4 + 1.96 * se0)
    lo, hi = A.ci(d4n)
    row["h4_refit_basic_lo"], row["h4_refit_basic_hi"] = 2 * h4 - hi, 2 * h4 - lo
    return row


def fast_draws(scores, y, st, cl, draws, seed=0):
    """controls.cluster_bootstrap for signals that take only the values 0, 1/3, 2/3, 1: the same random numbers and results, from counts."""
    rng, groups = np.random.default_rng(seed), []
    for s in np.unique(st):
        m = st == s
        j = np.unique(cl[m], return_inverse=True)[1]
        tab = np.zeros((len(scores), j.max() + 1, 2, 4))  # signal, cluster, right/wrong, value
        for i, v in enumerate(scores.values()):
            np.add.at(tab[i], (j, y[m].astype(int), np.rint(3 * v[m]).astype(int)), 1)
        groups.append((tab, np.zeros((draws, j.max() + 1))))
    for r in range(draws):
        for tab, w in groups:
            w[r] = np.bincount(rng.integers(0, w.shape[1], w.shape[1]), minlength=w.shape[1])
    total = 0
    for tab, w in groups:
        c = np.einsum("rc,scyv->sryv", w, tab, optimize=True)
        right, wrong = c[:, :, 0], c[:, :, 1]
        total = total + (wrong * (np.cumsum(right, -1) - right / 2)).sum(-1) / (right.sum(-1) * wrong.sum(-1)) / len(groups)
    return dict(zip(scores, total))


def family_member(args):
    """p-values of H1-H4 exactly as v4d_analyze computes them (2,000 draws for the signals)."""
    import v4d_analyze as An

    name, seed = args
    per, kw = SCENARIOS[name]
    S = simulate(study_design(per), np.random.default_rng([seed, 99, sum(map(ord, name))]), **kw)
    y, st = S.error.to_numpy(), S.dataset.to_numpy()
    raw = {s: S[f"dis_{s}"].to_numpy() for s in SIG}
    fit = {m: A.crossfit(S, FEATURES + c, y) for m, c in (("LR", []), ("LR+nested", ["dis_nested"]))}
    codes, cl = np.unique(st, return_inverse=True)[1], S.cluster.to_numpy()
    bt = fast_draws(raw, y, codes, cl, 2000)
    if seed == 0:  # the shortcut must give the study's own numbers
        slow = cluster_bootstrap(raw, y, codes, cl, 100)
        assert all(np.allclose(slow[k], bt[k][:100], atol=1e-12, rtol=0) for k in raw)
    bt |= T.refit_bootstrap(S, {}, {"LR": FEATURES, "LR+nested": FEATURES + ["dis_nested"]}, y, 200)
    return [An.contrast("sim", n, a, b, raw | fit, bt, y, st)["p"] for n, a, b in An.PAIRS[:4]]


def family(name, n, workers=8):
    """Four invented models x H1-H4 per family."""
    with ProcessPoolExecutor(workers) as ex:
        p = np.array(list(ex.map(family_member, [(name, i) for i in range(4 * n)], chunksize=4))).reshape(n, 4, 4)
    h = np.array([A.holm(f.ravel()).reshape(4, 4) for f in p])
    row = dict(scenario=name, families=n, any_after_holm=(h < 0.05).any((1, 2)).mean(), any_H1_H3=(h[:, :, :3] < 0.05).any((1, 2)).mean(), any_H4=(h[:, :, 3] < 0.05).any(1).mean())
    return row | {f"single_test_H{k + 1}": (p[:, :, k] < 0.05).mean() for k in range(4)}


def run(name, n, B, first=0, workers=8, jack=True):
    with ProcessPoolExecutor(workers) as ex:
        return pd.DataFrame(ex.map(study, [(name, first + i, B, jack) for i in range(n)], chunksize=4))


def summarise(R, truth):
    """Coverage of the average estimate over many simulated studies, and how often the interval excludes zero."""
    rows = []
    for k in [c[:-3] for c in R.columns if c.endswith("_lo")]:
        h = k[:2]
        lo, hi, t = R[k + "_lo"], R[k + "_hi"], truth[h]
        rows.append(dict(scenario=R.scenario[0], method=k, studies=len(R), truth=t, mean_estimate=R[h].mean(), true_sd=R[h].std(), mean_width=(hi - lo).mean(),
                         coverage=((lo <= t) & (t <= hi)).mean(), excludes_zero=((lo > 0) | (hi < 0)).mean(), wrong_sign=((hi < 0) if t >= 0 else (lo > 0)).mean()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    mode, name, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    t0 = time.time()
    if mode == "family":
        folder = A.ROOT / "analysis" / "v4d_checked"
        folder.mkdir(parents=True, exist_ok=True)
        row = pd.DataFrame([family(name, n)])
        row.to_csv(folder / f"sim_family_{name}.csv", index=False)
        print(row.round(3).to_string(index=False), f"{time.time() - t0:.0f}s")
        sys.exit()
    folder = OUT / ("validate" if mode == "validate" else "choice")
    folder.mkdir(parents=True, exist_ok=True)
    B, first = int(sys.argv[4]), 10_000 if mode == "validate" else 0
    # The true value: the mean estimate over separate studies, without any bootstrap.
    truth = run(name, 5 * n, 0, first=1_000_000 + first)
    R = run(name, n, B, first, jack=mode != "validate")
    R.to_csv(folder / f"{name}.csv", index=False)
    out = summarise(R, truth[["h1", "h4"]].mean())
    out["lr_auroc"] = truth.lr.mean()
    out["bootstrap_sd"] = [R[{"h1": "h1_sd"}.get(m[:2], "h4_sd_fixed" if "fixed" in m else "h4_sd_refit")].mean() if "jack" not in m else np.nan for m in out.method]
    out["true_sd"] = [truth[m[:2]].std() for m in out.method]
    out.to_csv(folder / f"{name}_summary.csv", index=False)
    print(out[out.method.isin(["h1_pct", "h4_fixed_pct", "h4_refit_pct", "h4_refit_norm"]) | (mode == "run")].round(4).to_string(index=False), f"{time.time() - t0:.0f}s", flush=True)
