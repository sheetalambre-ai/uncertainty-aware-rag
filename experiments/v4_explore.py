"""POST HOC checks, designed after seeing the v4 primary results. Exploratory; not part of the protocol.

  python experiments/v4_explore.py flan     (writes analysis/v4/explore_flan.csv)
Differences carry 95% paired cluster-bootstrap CIs, uncorrected for multiplicity.
"""
import sys

import numpy as np
import pandas as pd

import v4_analyze as A
from uncertainty_rag.controls import agreement, auroc, cluster_bootstrap, qa_f1, stratified_auroc

tag, B = sys.argv[1], 1000
df = A.load(tag, "main")
raw = {r["id"]: r for r in A.read_jsonl(A.OUT / f"gen_{tag}_main.jsonl")}
qs = {q["id"]: q for q in A.read_jsonl(A.OUT / "questions.jsonl")}
ONE = {**{c: c for cs in A.CONDS.values() for c in cs}, **{f"sample_{i}": i for i in range(3)}}
for name, c in ONE.items():
    ans = [raw[i]["samples"][c] if isinstance(c, int) else raw[i]["out"][c]["prediction"] for i in df.id]
    df[f"d_{name}"] = [1 - agreement(a, b) for a, b in zip(df.answer, ans)]
    df[f"acc_{name}"] = [qa_f1(a, qs[i]["golds"], qs[i]["answerable"]) >= 0.5 for a, i in zip(ans, df.id)]
for j, k in enumerate((1, 2, 4)):
    df[f"subgold_{k}"] = [any(qs[i]["is_gold"][p] for p in qs[i]["subsets"][j]) for i in df.id]
rows = []


def rec(check, name, value, lo=np.nan, hi=np.nan, n=np.nan):
    rows.append(dict(model=tag, check=check, name=name, value=value, lo=lo, hi=hi, n=n))


def compare(check, sub, y, scores, pairs=()):
    sub = sub.reset_index(drop=True)
    y, st = np.asarray(y), sub.dataset.to_numpy()
    bt = cluster_bootstrap(scores, y, st, sub.cluster.to_numpy(), B)
    est = {k: stratified_auroc(v, y, st) for k, v in scores.items()}
    for k in scores:
        rec(check, k, est[k], *A.ci(bt[k]), len(sub))
    for a, b in pairs:
        rec(check, f"{a} - {b}", est[a] - est[b], *A.ci(bt[a] - bt[b]), len(sub))


S = df[~df.abstain].reset_index(drop=True)
y = S.error.to_numpy()
dis = {s: S[f"dis_{s}"].to_numpy() for s in A.SIGNALS}
H = [("nested", s) for s in A.SIGNALS[1:]]

# 1. How accurate are the comparison answers themselves?
for c in ONE:
    rec("1 comparison-answer accuracy", c, S[f"acc_{c}"].mean(), n=len(S))
rec("1 comparison-answer accuracy", "target a6", 1 - y.mean(), n=len(S))
# 2. One extra call instead of three.
one = {c: S[f"d_{c}"].to_numpy() for c in ONE}
compare("2 single comparison", S, y, one | {"nested": dis["nested"]},
        [("nested", "nested_1"), ("nested_1", "subset_1"), ("nested_1", "perm_0"), ("nested_1", "sample_0")])
# 3. Equal size AND gold present in both contexts: does rank still matter?
for k in (1, 2, 4):
    m = S.answerable & (S[f"gold_{k}"] > 0) & S[f"subgold_{k}"]
    m &= S.dataset.isin([d for d, g in S[m].groupby("dataset") if g.error.nunique() == 2])
    T = S[m]
    compare(f"3 gold in both, size {k}", T, T.error, {c: T[f"d_{c}_{k}"].to_numpy() for c in ("nested", "subset")},
            [("nested", "subset")])
# 4. Other error definitions, answerable only.
for t in (0.3, 0.8, 1.0):
    compare(f"4 error = F1 < {t}", S, (S.f1_6 < t).to_numpy(), dis, H)
T = S[S.answerable]
compare("4 answerable only", T, T.error, {s: T[f"dis_{s}"].to_numpy() for s in A.SIGNALS}, H)
# 5. Combined models: is nested still useful after the controls, or after depth-1 telemetry?
base, d1 = A.single_depth(6), [c for c in A.single_depth(1) if c.startswith(("gen", "nli"))]
ctrl = ["dis_subset", "dis_perm", "dis_sample"]
mods = {"LR": base, "LR+nested": base + ["dis_nested"], "LR+a1": base + ["d_nested_1"], "LR+controls": base + ctrl,
        "LR+controls+nested": base + ctrl + ["dis_nested"], "LR+depth1": base + d1,
        "LR+depth1+nested": base + d1 + ["dis_nested"]}
compare("5 combined", S, y, {k: A.crossfit(S, c, y) for k, c in mods.items()},
        [("LR+a1", "LR"), ("LR+nested", "LR+a1"), ("LR+controls+nested", "LR+controls"),
         ("LR+depth1+nested", "LR+depth1")])
# 6. H4 under 20 other fold assignments.
orig, d = A.folds, []
for s in range(1, 21):
    A.folds = lambda x, seed=0, s=s: orig(x, s)
    d.append(stratified_auroc(A.crossfit(S, base + ["dis_nested"], y), y, S.dataset.to_numpy())
             - stratified_auroc(A.crossfit(S, base, y), y, S.dataset.to_numpy()))
A.folds = orig
rec("6 H4 over 20 fold seeds", "mean (min, max)", np.mean(d), min(d), max(d), len(S))
out = pd.DataFrame(rows)
out.to_csv(A.AN / f"explore_{tag}.csv", index=False)
print(out.round(3).to_string(index=False))
