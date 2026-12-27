"""Analysis for V4C_PROTOCOL.md. Written before any v4c answer was generated.

  python experiments/v4c_analyze.py weak      -> analysis/v4/weak_*.csv
  python experiments/v4c_analyze.py samples   -> analysis/v4/samples10_*.csv
  python experiments/v4c_analyze.py selfcheck -> runs the weak analysis on the published v4 data (writes nothing)
"""
import sys

import numpy as np
import pandas as pd

import v4_analyze as A
import v4c_run as C
from uncertainty_rag.controls import agreement, auroc, cluster_bootstrap, stratified_auroc

B = 2000


def load(tag, folder):
    A.OUT = folder
    df = A.load(tag, "main")
    df["a1"] = [1 - agreement(a, b) for a, b in zip(df.answer, df.ans_1)]
    return df


def p_value(d):
    return min(1.0, 2 * min(np.sum(d <= 0) + 1, np.sum(d >= 0) + 1) / (len(d) + 1))


def contrast(tag, name, a, b, sc, bt, y, st):
    d = bt[a] - bt[b]
    l90 = A.ci(d, 90)
    return dict(model=tag, contrast=name, n=len(y), diff=stratified_auroc(sc[a], y, st) - stratified_auroc(sc[b], y, st),
                lo=A.ci(d)[0], hi=A.ci(d)[1], lo90=l90[0], hi90=l90[1], p=p_value(d),
                smallest_margin=np.abs(l90).max(), equivalent=bool(np.abs(l90).max() < A.MARGIN))


def scores_table(tag, sc, bt, y, st):
    return [dict(model=tag, score=k, n=len(y), error_rate=y.mean(), auroc=stratified_auroc(v, y, st),
                 lo=A.ci(bt[k])[0], hi=A.ci(bt[k])[1], **{d: auroc(v[st == d], y[st == d]) for d in np.unique(st)})
            for k, v in sc.items()]


def signals(S):
    y, base = S.error.to_numpy(), A.single_depth(6)
    return {**{s: S[f"dis_{s}"].to_numpy() for s in A.SIGNALS}, "a1": S.a1.to_numpy(), "token NLL": S.gen_nll_6.to_numpy(),
            "LR": A.crossfit(S, base, y), "LR+nested": A.crossfit(S, base + ["dis_nested"], y),
            "LR+a1": A.crossfit(S, base + ["a1"], y)}


PAIRS = [("W1 nested - subset", "nested", "subset"), ("W2 nested - perm", "nested", "perm"),
         ("W3 nested - sample", "nested", "sample"), ("W4 LR+nested - LR", "LR+nested", "LR"),
         ("W5 LR+a1 - LR", "LR+a1", "LR"), ("W6 LR+nested - LR+a1", "LR+nested", "LR+a1")]


def finish(rows, tested):
    T = pd.DataFrame(rows)
    m = T.contrast.str.match(tested)
    T.loc[m, "p_holm"] = A.holm(T.p[m])
    T.loc[~m, "p"] = np.nan
    return T


def shift(tag, old, new, so, sn):
    """Change in each contrast from strong to weak retrieval, resampling clusters jointly."""
    rng, D = np.random.default_rng(1), {n: [] for n, _, _ in PAIRS}
    ds = sorted(old.dataset.unique())
    idx = []
    for d in ds:
        cl = sorted(set(old.cluster[old.dataset == d]) | set(new.cluster[new.dataset == d]))
        idx.append([(np.flatnonzero((old.dataset == d) & (old.cluster == c)),
                     np.flatnonzero((new.dataset == d) & (new.cluster == c))) for c in cl])
    yo, yn, to, tn = old.error.to_numpy(), new.error.to_numpy(), old.dataset.to_numpy(), new.dataset.to_numpy()
    for _ in range(B // 2):
        pick = [g[j] for g in idx for j in rng.integers(0, len(g), len(g))]
        io, iw = (np.concatenate([p[k] for p in pick]) for k in (0, 1))
        for n, a, b in PAIRS:
            f = lambda s, y, t, i: stratified_auroc(s[a][i], y[i], t[i]) - stratified_auroc(s[b][i], y[i], t[i])
            D[n].append(f(sn, yn, tn, iw) - f(so, yo, to, io))
    out = []
    for n, a, b in PAIRS:
        est = (stratified_auroc(sn[a], yn, tn) - stratified_auroc(sn[b], yn, tn)
               - stratified_auroc(so[a], yo, to) + stratified_auroc(so[b], yo, to))
        out.append(dict(model=tag, contrast=n, change=est, lo=A.ci(D[n])[0], hi=A.ci(D[n])[1]))
    return out


def weak(folder, tags):
    tests, table, change, extra = [], [], [], []
    for tag in tags:
        full = load(tag, folder)
        S = full[~full.abstain].reset_index(drop=True)
        y, st, sc = S.error.to_numpy(), S.dataset.to_numpy(), signals(S)
        bt = cluster_bootstrap(sc, y, st, S.cluster.to_numpy(), B)
        table += scores_table(tag, sc, bt, y, st)
        tests += [contrast(tag, n, a, b, sc, bt, y, st) for n, a, b in PAIRS]
        for ds, g in full.groupby("dataset"):
            q = g[g.answerable]
            extra.append(dict(model=tag, group=f"summary {ds}", n=len(g), refusals=g.abstain.mean(),
                              **{f"f1_k{k}": g[f"f1_{k}"].mean() for k in A.DEPTHS},
                              **{f"recall_k{k}": (q[f"gold_{k}"] > 0).mean() for k in A.DEPTHS}))
        for name, m in (("gold at rank 1", S.gold_1 > 0), ("gold later or never", S.gold_1 == 0)):
            T = S[S.answerable & m]
            extra.append(dict(model=tag, group=name, n=len(T), error_rate=T.error.mean(),
                              **{f"auroc_{s}": stratified_auroc(T[c].to_numpy(), T.error.to_numpy(), T.dataset.to_numpy())
                                 for s, c in (("a1", "a1"), ("nested", "dis_nested"), ("subset", "dis_subset"))}))
        if folder != C.STRONG:
            O = load(tag, C.STRONG)
            O = O[~O.abstain].reset_index(drop=True)
            change += shift(tag, O, S, signals(O), sc)
    return dict(tests=finish(tests, "W[1-5]"), auroc=pd.DataFrame(table), change=pd.DataFrame(change), extra=pd.DataFrame(extra))


def samples(tags):
    tests, table = [], []
    for tag in tags:
        df = load(tag, C.STRONG)
        ten = {r["id"]: r["samples"] for r in A.read_jsonl(C.OUT / f"samples10_{tag}.jsonl")}
        se = {r["id"]: r["se"] for r in A.read_jsonl(C.OUT / f"se10_{tag}.jsonl")}
        S = df[~df.abstain].reset_index(drop=True)
        S["sample10"] = [1 - np.mean([agreement(a, x) for x in ten[i]]) for a, i in zip(S.answer, S.id)]
        S["se10"] = S.id.map(se)
        assert S.se10.notna().all()
        y, st, base = S.error.to_numpy(), S.dataset.to_numpy(), A.single_depth(6)
        sc = {"nested": S.dis_nested.to_numpy(), "a1": S.a1.to_numpy(), "sample": S.dis_sample.to_numpy(),
              "sample10": S.sample10.to_numpy(), "se10": S.se10.to_numpy(), "LR": A.crossfit(S, base, y),
              "LR+se10": A.crossfit(S, base + ["se10"], y),
              "LR+se10+nested": A.crossfit(S, base + ["se10", "dis_nested"], y)}
        bt = cluster_bootstrap(sc, y, st, S.cluster.to_numpy(), B)
        table += scores_table(tag, sc, bt, y, st)
        tests += [contrast(tag, n, a, b, sc, bt, y, st) for n, a, b in (
            ("S1 nested - sample10", "nested", "sample10"), ("S2 nested - se10", "nested", "se10"),
            ("S3 LR+se10+nested - LR+se10", "LR+se10+nested", "LR+se10"), ("sample10 - sample", "sample10", "sample"),
            ("LR+se10 - LR", "LR+se10", "LR"))]
    return dict(tests=finish(tests, "S[123] "), auroc=pd.DataFrame(table))


if __name__ == "__main__":
    mode, tags = sys.argv[1], sys.argv[2:] or ["flan", "qwen"]
    out = samples(tags) if mode == "samples" else weak(C.STRONG if mode == "selfcheck" else C.OUT, tags)
    pd.set_option("display.width", 220, "display.max_columns", 40)
    for k, v in out.items():
        if mode != "selfcheck" and len(tags) == 2:
            v.to_csv(A.AN / f"{'weak' if mode == 'weak' else 'samples10'}_{k}.csv", index=False)
        print(f"\n== {k}\n{v.round(3).to_string(index=False)}")
