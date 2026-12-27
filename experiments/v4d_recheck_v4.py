"""The paper's regression contrasts on the confirmation questions and under weaker retrieval, with refitted intervals. Reads v4 data, changes nothing there.

  python experiments/v4d_recheck_v4.py <confirm|weak> <flan|qwen>   -> analysis/v4d_checked/original/refit_<set>_<model>.csv
"""
import sys

import numpy as np
import pandas as pd

import v4_analyze as A
import v4c_analyze as Z
import v4c_run as C
import v4d_stats as T
from uncertainty_rag.controls import agreement

which, tag = sys.argv[1:]
base = A.single_depth(6)
MODELS = {"LR": base, "LR+nested": base + ["dis_nested"], "LR+a1": base + ["a1"]}


def confirm_draws(old, new, n_boot=500):
    """The confirmation regressions are trained on the first study, so both sets are resampled, clusters jointly, and refitted.
    Returns the published estimate's scores (every row once) and the bootstrap AUROCs."""
    both = pd.concat([old.assign(new=False), new.assign(new=True)], ignore_index=True)
    st, isnew, yb = both.dataset.to_numpy(), both.new.to_numpy(), both.error.to_numpy()
    names, cl = np.unique(st + "|" + both.cluster.astype(str).to_numpy(), return_inverse=True)
    groups = [np.unique(cl[st == s]) for s in np.unique(st)]
    rng = np.random.default_rng(0)
    fold = np.full(len(both), -1)
    for f, (_, te) in enumerate(A.folds(new)):
        fold[len(old) + te] = f
    of = np.full(len(names), -1)  # the fold in which a cluster's new questions are scored; its first-study rows never train that fold
    of[cl[isnew]] = fold[isnew]
    of = of[cl]
    k = fold.max() + 1
    X = {m: T.design(both, c) for m, c in MODELS.items()}
    train = np.array([(~isnew) & (of != f) for f in range(k)], float)

    def auc(count):
        ix = np.repeat(np.arange(len(both)), count.astype(int))
        ix = ix[isnew[ix]]
        out = {}
        for m, x in X.items():
            eta = T.fit_logistic(x, yb.astype(float), train * count) @ x.T
            p = eta[np.maximum(fold, 0), np.arange(len(both))]
            out[m] = Z.stratified_auroc(p[ix], yb[ix], st[ix])
        return out

    point, draws = auc(np.ones(len(both))), {m: np.empty(n_boot) for m in X}
    for b in range(n_boot):
        w = np.zeros(len(names))
        for g in groups:
            w[g] = np.bincount(rng.integers(0, len(g), len(g)), minlength=len(g))
        for m, v in auc(w[cl]).items():
            draws[m][b] = v
    return point, draws


if which == "weak":
    df = Z.load(tag, C.OUT)
    S = df[~df.abstain].reset_index(drop=True)
    y, st, sc = S.error.to_numpy(), S.dataset.to_numpy(), Z.signals(S)
    bt = T.refit_bootstrap(S, {}, MODELS, y, 2000)
    point = {m: Z.stratified_auroc(sc[m], y, st) for m in MODELS}
else:
    A.OUT = C.STRONG
    sets = []
    for split in ("main", "confirm"):
        d = A.load(tag, split)
        raw = {r["id"]: r for r in A.read_jsonl(A.OUT / f"gen_{tag}_{split}.jsonl")}
        d["a1"] = [1 - agreement(a, raw[i]["out"]["nested_1"]["prediction"]) for a, i in zip(d.answer, d.id)]
        sets.append(d[~d.abstain].reset_index(drop=True))
    S = sets[1]
    point, bt = confirm_draws(*sets)
old = pd.read_csv(A.AN / f"{which}_tests.csv")
rows = []
for a, b, was in (("LR+nested", "LR", "LR+nested - LR"), ("LR+a1", "LR", "LR+a1 - LR"), ("LR+nested", "LR+a1", "LR+nested - LR+a1")):
    est = point[a] - point[b]
    o = old[(old.model == tag) & old.contrast.str.endswith(" " + was)].iloc[0]
    assert abs(o["diff"] - est) < (1e-9 if which == "weak" else 1e-3) and o.n == len(S)  # confirm: another solver, a few pairs swap
    est = o["diff"]
    d = bt[a] - bt[b]
    (lo, hi), (l90, h90) = T.normal_interval(est, d), T.normal_interval(est, d, 90)
    rows.append(dict(set=which, model=tag, contrast=o.contrast, n=len(S), diff=est, old_lo=o.lo, old_hi=o.hi, lo=lo, hi=hi, old_lo90=o.lo90, old_hi90=o.hi90, lo90=l90, hi90=h90,
                     old_p=o.p, p=T.normal_p(est, d), old_p_holm=o.p_holm, old_equivalent=o.equivalent, equivalent=bool(max(-l90, h90) < A.MARGIN)))
pd.DataFrame(rows).to_csv(A.ROOT / "analysis" / "v4d_checked" / "original" / f"refit_{which}_{tag}.csv", index=False)
