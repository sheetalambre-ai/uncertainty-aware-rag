"""Analysis for experiments/V4E_PROTOCOL.md. Writes analysis/v4e.

  python experiments/v4e_analyze.py selftest    validity check 3: known answers in place of the anchored ones
  python experiments/v4e_analyze.py part flan   (and qwen; independent, run in parallel)
  python experiments/v4e_analyze.py merge       Holm correction and verdicts
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import v4_analyze as A
import v4d_stats as T
import v4e_run as E
from uncertainty_rag.controls import agreement, auroc, cluster_bootstrap, qa_f1, stratified_auroc

AN = A.ROOT / "analysis" / "v4e"
BASE = A.single_depth(6)
MODELS = {"LR+nested": BASE + ["dis_nested"], "LR+anchored": BASE + ["dis_anchored"]}
SIZES = (2, 4)


def load(tag, source="anchored"):
    """All 1,800 questions. source: 'anchored' reads v4e; 'nested' or 'subset' puts stored v4 answers in its place (selftest)."""
    df = pd.concat([A.load(tag, s).assign(split=s) for s in ("main", "confirm")], ignore_index=True)
    old = {r["id"]: r["out"] for s in ("main", "confirm") for r in A.read_jsonl(A.OUT / f"gen_{tag}_{s}.jsonl")}
    if source == "anchored":
        rows = A.read_jsonl(E.OUT / f"gen_{tag}.jsonl")
        new = {r["id"]: [r["out"][f"anchored_{k}"]["prediction"] for k in SIZES] for r in rows}
        assert len(rows) == len(new) == len(df) and set(new) == set(df.id), "incomplete or duplicated rows"
        assert all(r["sets"] == E.anchored_sets(r["id"]) for r in rows), "passage sets do not match the seed"
        first = df.ans_1
    else:
        new = {i: [old[i][f"{source}_{k}"]["prediction"] for k in SIZES] for i in df.id}
        first = [old[i][f"{source}_1"]["prediction"] for i in df.id]
    q = {r["id"]: r for r in A.read_jsonl(A.OUT / "questions.jsonl")}
    for j, k in enumerate(SIZES):
        ans = [new[i][j] for i in df.id]
        df[f"dis_anchored_{k}"] = [1 - agreement(a, b) for a, b in zip(df.answer, ans)]
        df[f"dis_nested_{k}"] = [1 - agreement(a, b) for a, b in zip(df.answer, df[f"ans_{k}"])]
        df[f"acc_anchored_{k}"] = [qa_f1(a, q[i]["golds"], q[i]["answerable"]) >= 0.5 for a, i in zip(ans, df.id)]
    df["dis_one"] = [1 - agreement(a, b) for a, b in zip(df.answer, first)]
    df["dis_anchored"] = df[["dis_one", "dis_anchored_2", "dis_anchored_4"]].mean(axis=1)
    return df


def fixed_folds(S):
    """Five folds of whole clusters. Uses a stable sort, so they do not depend on the NumPy build."""
    names, cl = np.unique(S.cluster.to_numpy(), return_inverse=True)
    return T.assign_folds(np.bincount(cl, minlength=len(names)), np.random.default_rng(0))[cl]


def boot_p(d):
    return min(1.0, 2 * min(np.sum(d <= 0) + 1, np.sum(d >= 0) + 1) / (len(d) + 1))


def analyse(tag, df, n_boot=2000):
    S = df[~df.abstain].reset_index(drop=True)
    y, st, cl = S.error.to_numpy(), S.dataset.to_numpy(), S.cluster.to_numpy()
    sc = {k: S[f"dis_{k}"].to_numpy() for k in ("nested", "anchored", "subset", "one", "nested_2", "anchored_2", "nested_4", "anchored_4")}
    est, bt = {k: stratified_auroc(v, y, st) for k, v in sc.items()}, cluster_bootstrap(sc, y, st, cl, n_boot)
    tests, desc = [], []
    for name, a, b in (("E1 nested - anchored", "nested", "anchored"), ("E3 anchored - subset", "anchored", "subset")):
        d = bt[a] - bt[b]
        (lo, hi), (lo90, hi90) = A.ci(d), A.ci(d, 90)
        tests.append(dict(model=tag, contrast=name, n=len(S), diff=est[a] - est[b], lo=lo, hi=hi, lo90=lo90, hi90=hi90, p=boot_p(d)))
    fold, yf = fixed_folds(S)[None], y.astype(float)
    fit = {m: stratified_auroc(T.cross_fit(T.design(S, c), yf, np.ones((1, len(S))), fold)[0], y, st) for m, c in MODELS.items()}
    rb = T.refit_bootstrap(S, {}, MODELS, y, n_boot)
    e, d = fit["LR+nested"] - fit["LR+anchored"], rb["LR+nested"] - rb["LR+anchored"]
    (lo, hi), (lo90, hi90) = T.normal_interval(e, d), T.normal_interval(e, d, 90)
    tests.append(dict(model=tag, contrast="E2 LR+nested - LR+anchored", n=len(S), diff=e, lo=lo, hi=hi, lo90=lo90, hi90=hi90, p=np.nan))
    for k, v in sc.items():
        desc.append(dict(model=tag, kind="AUROC", name=k, value=est[k], lo=A.ci(bt[k])[0], hi=A.ci(bt[k])[1], n=len(S)))
    for k in SIZES:
        d = bt[f"nested_{k}"] - bt[f"anchored_{k}"]
        desc.append(dict(model=tag, kind="size alone", name=f"nested - anchored, {k} passages", value=est[f"nested_{k}"] - est[f"anchored_{k}"],
                         lo=A.ci(d)[0], hi=A.ci(d)[1], n=len(S)))
        desc.append(dict(model=tag, kind="comparison-answer accuracy", name=f"nested, {k} passages", value=(S[f"f1_{k}"] >= 0.5).mean(), n=len(S)))
        desc.append(dict(model=tag, kind="comparison-answer accuracy", name=f"anchored, {k} passages", value=S[f"acc_anchored_{k}"].mean(), n=len(S)))
    for g, m in [(s, (S.split == s).to_numpy()) for s in ("main", "confirm")]:
        desc.append(dict(model=tag, kind="E1 by split", name=g, value=np.subtract(*(stratified_auroc(sc[k][m], y[m], st[m]) for k in ("nested", "anchored"))), n=int(m.sum())))
    for g in np.unique(st):
        m = st == g
        desc.append(dict(model=tag, kind="E1 by dataset", name=g, value=auroc(sc["nested"][m], y[m]) - auroc(sc["anchored"][m], y[m]), n=int(m.sum())))
    return pd.DataFrame(tests), pd.DataFrame(desc)


def verdict(r):
    equivalent = r.lo90 > -A.MARGIN and r.hi90 < A.MARGIN
    if r.p_holm < 0.05:
        size = " (but within +/-.03)" if equivalent else ""
        return ("first higher" if r["diff"] > 0 else "second higher") + size
    return "equivalent within .03" if equivalent else "inconclusive"


def selftest():
    pub = pd.read_csv(A.AN / "main_primary.csv").set_index(["model", "contrast"])["diff"]
    for tag in ("flan", "qwen"):
        same = load(tag, "nested")
        assert np.allclose(same.dis_anchored, same.dis_nested, atol=1e-12)
        S = load(tag, "subset")
        S = S[(S.split == "main") & ~S.abstain]
        y, st = S.error.to_numpy(), S.dataset.to_numpy()
        h1 = stratified_auroc(S.dis_nested.to_numpy(), y, st) - stratified_auroc(S.dis_anchored.to_numpy(), y, st)
        assert abs(h1 - pub[tag, "H1 nested - subset"]) < 1e-9, h1
        print(f"{tag}: zero for identical answers; H1 reproduced ({h1:+.4f})")


def main(cmd, tag=None):
    AN.mkdir(parents=True, exist_ok=True)
    if cmd == "selftest":
        return selftest()
    if cmd == "part":
        for name, t in zip(("tests", "descriptive"), analyse(tag, load(tag))):
            t.to_csv(AN / f"{name}_{tag}.csv", index=False, lineterminator="\n")
            print(t.round(4).to_string(index=False))
        return
    t = pd.concat([pd.read_csv(AN / f"tests_{m}.csv") for m in ("flan", "qwen")], ignore_index=True)
    t["p_holm"] = np.nan
    two_sided = t.p.notna()
    t.loc[two_sided, "p_holm"] = A.holm(t.p[two_sided])
    t["verdict"] = t.apply(verdict, axis=1)
    t.to_csv(AN / "tests.csv", index=False, lineterminator="\n")
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
