"""EXPLORATORY checks of the agreement signal, from data/v4_scores.csv only. Designed after all v4 results were seen.

  python experiments/robustness.py flan     (then qwen; independent, run in parallel) -> analysis/robustness/<model>.csv

1. Is the signal about retrieval depth, or would any second opinion do? The other model's answer serves as the comparison.
2. Does it hold in each dataset?
3. Are the combined risk scores calibrated on unused questions?
4. What does the signal buy when only the safest answers are kept?
Intervals are 95%, resample articles or passages, and are not corrected for multiple comparisons.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import reproduce_headline as R
import v4_analyze as A
import v4d_stats as T
from uncertainty_rag.controls import auroc, cluster_bootstrap, stratified_auroc

AN, DRAWS = A.ROOT / "analysis" / "robustness", 2000
BASE = A.single_depth(6)
SINGLE = {"depths 1, 2, 4": "dis_nested", "top passage": "dis_top1", "other model": "dis_other", "3 samples": "dis_sample"}
COMBINED = {"single-depth": BASE, "+ top passage": BASE + ["dis_top1"], "+ depths 1, 2, 4": BASE + ["dis_nested"],
            "+ other model": BASE + ["dis_other"], "+ top passage + other model": BASE + ["dis_top1", "dis_other"]}
COVERAGE = 0.5


def error_when_keeping(risk, y, share):
    """Error rate among the `share` of answers with the lowest risk; tied answers at the cut count in proportion."""
    k = share * len(y)
    order = np.argsort(risk, kind="stable")
    cut = risk[order][int(np.ceil(k)) - 1]
    below, tied = risk < cut, risk == cut
    return (y[below].sum() + y[tied].mean() * (k - below.sum())) / k


def calibration_error(p, y, bins=10):
    """Mean gap between predicted and observed error rate over equal-sized bins."""
    parts = np.array_split(np.argsort(p, kind="stable"), bins)
    return sum(len(b) * abs(p[b].mean() - y[b].mean()) for b in parts) / len(y)


def resample(df, n_boot, seed=0):
    """Row indices of cluster bootstrap draws within each dataset."""
    rng, st, cl = np.random.default_rng(seed), df.dataset.to_numpy(), df.cluster.to_numpy()
    groups = [[np.flatnonzero((st == s) & (cl == c)) for c in np.unique(cl[st == s])] for s in np.unique(st)]
    for _ in range(n_boot):
        yield np.concatenate([g[j] for g in groups for j in rng.integers(0, len(g), len(g))])


def analyse(tag):
    A.folds = R.recorded_folds  # used by A.crossfit
    df, rows = R.scores(), []
    df = df[df.model == tag].reset_index(drop=True)
    main, new = (df[df.split == s].reset_index(drop=True) for s in ("main", "confirm"))

    def add(check, name, n, value, lo=np.nan, hi=np.nan):
        rows.append(dict(model=tag, check=check, name=name, n=n, value=value, lo=lo, hi=hi))

    # 1 and 2: signals on their own
    y, st = df.error.to_numpy(), df.dataset.to_numpy()
    sc = {k: df[c].to_numpy() for k, c in SINGLE.items()}
    bt = cluster_bootstrap(sc, y, st, df.cluster.to_numpy(), DRAWS)
    est = {k: stratified_auroc(v, y, st) for k, v in sc.items()}
    for k in sc:
        add("1 signal alone, AUROC", k, len(df), est[k], *A.ci(bt[k]))
    for a, b in (("other model", "top passage"), ("other model", "depths 1, 2, 4")):
        add("1 signal alone, difference", f"{a} - {b}", len(df), est[a] - est[b], *A.ci(bt[a] - bt[b]))
    for s in np.unique(st):
        d = df[st == s]
        b = cluster_bootstrap({k: d[c].to_numpy() for k, c in SINGLE.items()}, d.error.to_numpy(), d.dataset.to_numpy(), d.cluster.to_numpy(), DRAWS)
        for k, c in SINGLE.items():
            add(f"2 {s}, AUROC", k, len(d), auroc(d[c].to_numpy(), d.error.to_numpy()), *A.ci(b[k]))

    # 1: combined with single-depth scores, fitted and scored on the main questions with the recorded folds
    ym = main.error.to_numpy()
    fit = {k: stratified_auroc(A.crossfit(main, c, ym), ym, main.dataset.to_numpy()) for k, c in COMBINED.items()}
    bt = T.refit_bootstrap(main, {}, COMBINED, ym, DRAWS)
    for a, b in (("+ other model", "single-depth"), ("+ other model", "+ top passage"),
                 ("+ top passage + other model", "+ top passage"), ("+ top passage + other model", "+ other model")):
        add("1 combined, difference in AUROC", f"{a} vs {b}", len(main), fit[a] - fit[b], *T.normal_interval(fit[a] - fit[b], bt[a] - bt[b]))

    # 3 and 4: fitted on the main questions, scored on the unused ones (intervals treat the fitted model as given)
    yn, draws = new.error.to_numpy(float), list(resample(new, DRAWS))
    p = {k: R.transfer(main, new, c) for k, c in COMBINED.items()}
    add("3 unused questions, observed error rate", "all answers", len(new), yn.mean())
    for k, v in p.items():
        add("3 unused questions, mean predicted risk", k, len(new), v.mean())
        for name, f in (("3 unused questions, Brier score", lambda q, t: np.mean((q - t) ** 2)), ("3 unused questions, calibration error", calibration_error)):
            add(name, k, len(new), f(v, yn), *(A.ci([f(v[i], yn[i]) for i in draws]) if "Brier" in name else (np.nan, np.nan)))
        add(f"4 unused questions, error rate keeping the safest {COVERAGE:.0%}", k, len(new), error_when_keeping(v, yn, COVERAGE))
    for k in list(COMBINED)[1:]:
        d = [error_when_keeping(p[k][i], yn[i], COVERAGE) - error_when_keeping(p["single-depth"][i], yn[i], COVERAGE) for i in draws]
        add("4 change in that error rate", f"{k} vs single-depth", len(new),
            error_when_keeping(p[k], yn, COVERAGE) - error_when_keeping(p["single-depth"], yn, COVERAGE), *A.ci(d))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    AN.mkdir(parents=True, exist_ok=True)
    out = analyse(sys.argv[1])
    out.to_csv(AN / f"{sys.argv[1]}.csv", index=False, lineterminator="\n")
    print(out.round(3).to_string(index=False))
