"""Independent audit of the v4/v4b statistics. Shares no statistical code with v4_analyze.py.

  python experiments/v4_stats_audit.py recompute   raw rows -> contrasts, new bootstrap code and seed
  python experiments/v4_stats_audit.py coverage    simulated size of the CI/equivalence procedure
Writes analysis/v4/stats_audit_*.csv.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

import v4_analyze as A  # used for loading rows and for the published predictions only


def auc_weighted(s, y, w):
    """AUROC with integer case weights: equal to duplicating rows, computed without duplicating them."""
    o = np.argsort(s, kind="stable")
    s, y, w = s[o], y[o], w[o]
    start = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    pos, neg = np.add.reduceat(w * y, start), np.add.reduceat(w * ~y, start)
    below = np.cumsum(neg) - neg
    d = pos.sum() * neg.sum()
    return (pos * (below + neg / 2)).sum() / d if d else np.nan


def boot(scores, y, ds, cl, n, seed):
    rng = np.random.default_rng(seed)
    parts = []
    for d in np.unique(ds):
        i = np.flatnonzero(ds == d)
        parts.append((i, np.unique(cl[i], return_inverse=True)[1]))
    out = np.zeros((n, len(scores)))
    for b in range(n):
        for i, c in parts:
            w = np.bincount(rng.integers(0, c.max() + 1, c.max() + 1), minlength=c.max() + 1)[c]
            out[b] += [auc_weighted(s[i], y[i], w) / len(parts) for s in scores]
    return out


def recompute():
    rows = []
    pub = pd.read_csv(A.AN / "main_primary.csv")
    for tag in ("flan", "qwen"):
        d = A.load(tag, "main")
        d = d[~d.abstain].reset_index(drop=True)
        y, ds, cl = d.error.to_numpy(bool), d.dataset.to_numpy(), d.cluster.to_numpy()
        b = A.single_depth(6)
        S = {s: d[f"dis_{s}"].to_numpy() for s in A.SIGNALS}
        S |= {"LR": A.crossfit(d, b, y), "LRn": A.crossfit(d, b + ["dis_nested"], y)}
        for tr, te in A.folds(d):
            assert not set(cl[tr]) & set(cl[te]), "cluster shared by train and test fold"
        n = list(S)
        bt = boot(list(S.values()), y, ds, cl, 4000, 99)
        est = {k: np.mean([roc_auc_score(y[ds == g], v[ds == g]) for g in np.unique(ds)]) for k, v in S.items()}
        for h, a, c in (("H1", "nested", "subset"), ("H2", "nested", "perm"), ("H3", "nested", "sample"), ("H4", "LRn", "LR")):
            x = bt[:, n.index(a)] - bt[:, n.index(c)]
            o = pub[(pub.model == tag) & pub.contrast.str.startswith(h)].iloc[0]
            t = min(1, 2 * min((x <= 0).sum() + 1, (x >= 0).sum() + 1) / (len(x) + 1))
            z = abs(est[a] - est[c]) / x.std(ddof=1)
            from scipy.stats import norm
            rows.append(dict(model=tag, h=h, diff=est[a] - est[c], published=o["diff"], lo=np.percentile(x, 2.5),
                             pub_lo=o.lo, hi=np.percentile(x, 97.5), pub_hi=o.hi, p=t, p_wald=2 * norm.sf(z), pub_holm=o.p_holm))
    T = pd.DataFrame(rows)
    T["holm"] = multipletests(T.p, method="holm")[1]
    T["holm_wald"] = multipletests(T.p_wald, method="holm")[1]
    assert np.allclose(multipletests(pub.p, method="holm")[1], pub.p_holm), "Holm differs from statsmodels"
    assert np.allclose(T["diff"], T.published)
    # Margin sensitivity for every equivalence claim.
    M = []
    c = pd.read_csv(A.AN / "confirm_tests.csv")
    for _, r in c[c.contrast.str.startswith("C3")].iterrows():
        M.append(dict(model=r.model, lo90=r.lo90, hi90=r.hi90, smallest_margin=max(abs(r.lo90), abs(r.hi90)),
                      **{f"holds_{m}": max(abs(r.lo90), abs(r.hi90)) < m for m in (.01, .015, .02, .025, .03, .05)}))
    return T, pd.DataFrame(M)


def coverage(reps=300, n_boot=400):
    """Two correlated noisy scores of known, equal quality on the real cluster layout: how often is a true null rejected?"""
    d = A.load("flan", "main")
    d = d[~d.abstain].reset_index(drop=True)
    ds, cl = d.dataset.to_numpy(), d.cluster.to_numpy()
    c = np.unique(np.char.add(ds.astype(str), cl.astype(str)), return_inverse=True)[1]
    rng, rows = np.random.default_rng(5), []
    for shared in (0.0, 0.5):  # cluster effect that differs between the two scores
        rej = 0
        for r in range(reps):
            y = rng.random(len(d)) < 0.4
            base = y * 0.7 + rng.normal(size=len(d))
            # discretised like the agreement scores, so ties are present
            s = [np.round(base + rng.normal(size=len(d)) + shared * rng.normal(size=c.max() + 1)[c]) for _ in range(2)]
            bt = boot(s, y, ds, cl, n_boot, r)
            lo, hi = np.percentile(bt[:, 0] - bt[:, 1], [2.5, 97.5])
            rej += lo > 0 or hi < 0
        rows.append(dict(cluster_effect=shared, reps=reps, false_positive_rate=rej / reps, nominal=0.05))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_columns", 40)
    if sys.argv[1] == "recompute":
        T, M = recompute()
        T.to_csv(A.AN / "stats_audit_contrasts.csv", index=False)
        M.to_csv(A.AN / "stats_audit_margin.csv", index=False)
        print(T.round(4).to_string(index=False), "\n", M.round(4).to_string(index=False))
    else:
        C = coverage()
        C.to_csv(A.AN / "stats_audit_coverage.csv", index=False)
        print(C.to_string(index=False))
