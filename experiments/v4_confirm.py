"""Analysis for experiments/V4B_CONFIRM_PROTOCOL.md. Written before the confirmation data existed.

  python experiments/v4_confirm.py            (writes analysis/v4/confirm_tests.csv, confirm_auroc.csv)
"""
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import v4_analyze as A
from uncertainty_rag.controls import agreement, cluster_bootstrap, stratified_auroc

FIRST, NEW = sys.argv[1:3] if len(sys.argv) > 2 else ("main", "confirm")


def load(tag, split):
    df = A.load(tag, split)
    raw = {r["id"]: r for r in A.read_jsonl(A.OUT / f"gen_{tag}_{split}.jsonl")}
    df["a1"] = [1 - agreement(a, raw[i]["out"]["nested_1"]["prediction"]) for a, i in zip(df.answer, df.id)]
    df["s0"] = [1 - agreement(a, raw[i]["samples"][0]) for a, i in zip(df.answer, df.id)]
    return df[~df.abstain].reset_index(drop=True)


def transfer(old, new, cols):
    """Fit on first-study rows that share no cluster with the new questions being scored."""
    def X(d):
        return np.column_stack([d[cols].to_numpy(float)] + [d.dataset == n for n in sorted(old.dataset.unique())])
    p = np.full(len(new), np.nan)
    for _, te in A.folds(new):
        tr = old[~old.cluster.isin(new.cluster.iloc[te])]
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        p[te] = m.fit(X(tr), tr.error).predict_proba(X(new.iloc[te]))[:, 1]
    return p


tests, table = [], []
for tag in ("flan", "qwen"):
    old, new = load(tag, FIRST), load(tag, NEW)
    assert not set(old.id) & set(new.id), "confirmation questions overlap the first study"
    y, st, base = new.error.to_numpy(), new.dataset.to_numpy(), A.single_depth(6)
    sc = {"a1": new.a1.to_numpy(), "sample_0": new.s0.to_numpy(), **{s: new[f"dis_{s}"].to_numpy() for s in A.SIGNALS},
          "LR": transfer(old, new, base), "LR+a1": transfer(old, new, base + ["a1"]),
          "LR+nested": transfer(old, new, base + ["dis_nested"])}
    bt = cluster_bootstrap(sc, y, st, new.cluster.to_numpy(), 2000)
    for k in sc:
        table.append(dict(model=tag, score=k, n=len(new), error_rate=y.mean(), auroc=stratified_auroc(sc[k], y, st),
                          lo=A.ci(bt[k])[0], hi=A.ci(bt[k])[1]))
    for name, a, b in (("C1 a1 - one sample", "a1", "sample_0"), ("C2 LR+a1 - LR", "LR+a1", "LR"),
                       ("C3 LR+nested - LR+a1", "LR+nested", "LR+a1"), ("H1 nested - subset", "nested", "subset"),
                       ("H2 nested - perm", "nested", "perm"), ("H3 nested - sample", "nested", "sample"),
                       ("H4 LR+nested - LR", "LR+nested", "LR")):
        d = bt[a] - bt[b]
        l90 = A.ci(d, 90)
        tests.append(dict(model=tag, contrast=name, n=len(new),
                          diff=stratified_auroc(sc[a], y, st) - stratified_auroc(sc[b], y, st),
                          lo=A.ci(d)[0], hi=A.ci(d)[1], lo90=l90[0], hi90=l90[1],
                          p=min(1.0, 2 * min(np.sum(d <= 0) + 1, np.sum(d >= 0) + 1) / (len(d) + 1)),
                          equivalent=bool(l90[0] > -A.MARGIN and l90[1] < A.MARGIN)))
T = pd.DataFrame(tests)
m = T.contrast.str.match("C[12]")
T.loc[m, "p_holm"] = A.holm(T.p[m])
T.loc[~m, "p"] = np.nan  # descriptive contrasts carry no test
for d, n in ((T, "tests"), (pd.DataFrame(table), "auroc")):
    d.to_csv(A.AN / f"{NEW}_{n}.csv", index=False)
    print(d.round(3).to_string(index=False), "\n")
