"""Corrected intervals for every regression contrast in paper/v4: regressions refitted in each bootstrap draw (v4d_stats.py).
Never writes to analysis/v4. Estimates are the published ones, and each is reproduced before an interval is given.

  python experiments/v4_corrected.py part <change|explore|posthoc|relaxed> <flan|qwen>   (independent; run in parallel)
  python experiments/v4_corrected.py merge      -> analysis/v4_corrected/*.csv, same format as analysis/v4, with new Holm p-values
"""
import sys

import numpy as np
import pandas as pd

import v4_analyze as A
import v4c_analyze as Z
import v4c_run as C
import v4d_stats as T
from uncertainty_rag.controls import agreement, squad_normalize, stratified_auroc

NEW, CHECKED = A.ROOT / "analysis" / "v4_corrected", A.ROOT / "analysis" / "v4d_checked" / "original"
PARTS = NEW / "parts"
BASE = A.single_depth(6)
SMALL = {"LR": BASE, "LR+nested": BASE + ["dis_nested"], "LR+a1": BASE + ["a1"]}


def answered(tag, folder):
    d = Z.load(tag, folder)
    return d[~d.abstain].reset_index(drop=True)


def rows_for(name, tag, S, y, models, pairs, published):
    """published: {pair name: estimate}"""
    st = S.dataset.to_numpy()
    est = {m: stratified_auroc(A.crossfit(S, c, y), y, st) for m, c in models.items()}
    bt = T.refit_bootstrap(S, {}, models, y, 2000)
    out = []
    for label, a, b in pairs:
        e, d = est[a] - est[b], bt[a] - bt[b]
        assert abs(e - published[label]) < 1e-9, (label, e, published[label])
        (lo, hi), (lo90, hi90) = T.normal_interval(e, d), T.normal_interval(e, d, 90)
        out.append(dict(part=name, model=tag, contrast=label, n=len(S), diff=e, lo=lo, hi=hi, lo90=lo90, hi90=hi90, p=T.normal_p(e, d)))
    return out


def explore(tag):
    S = answered(tag, C.STRONG)
    ctrl, d1 = ["dis_subset", "dis_perm", "dis_sample"], [c for c in A.single_depth(1) if c.startswith(("gen", "nli"))]
    models = SMALL | {"LR+controls": BASE + ctrl, "LR+controls+nested": BASE + ctrl + ["dis_nested"],
                      "LR+depth1": BASE + d1, "LR+depth1+nested": BASE + d1 + ["dis_nested"]}
    o = pd.read_csv(A.AN / f"explore_{tag}.csv")
    o = o[o.check == "5 combined"].set_index("name").value
    pairs = [("LR+a1", "LR"), ("LR+nested", "LR+a1"), ("LR+controls+nested", "LR+controls"), ("LR+depth1+nested", "LR+depth1")]
    return rows_for("explore", tag, S, S.error.to_numpy(), models, [(f"{a} - {b}", a, b) for a, b in pairs], o)


def posthoc(tag):
    S = answered(tag, C.STRONG)
    ten = {r["id"]: r["samples"] for r in A.read_jsonl(C.OUT / f"samples10_{tag}.jsonl")}
    S["s10"] = [1 - np.mean([agreement(a, x) for x in ten[i]]) for a, i in zip(S.answer, S.id)]
    models = {"LR+s10": BASE + ["s10"], "LR+s10+nested": BASE + ["s10", "dis_nested"], "LR+s10+a1": BASE + ["s10", "a1"], "LR+nested": SMALL["LR+nested"]}
    o = pd.read_csv(A.AN / "samples10_posthoc.csv")
    pairs = [(f"{a} - LR+s10", a, "LR+s10") for a in ("LR+s10+nested", "LR+s10+a1", "LR+nested")]
    return rows_for("posthoc", tag, S, S.error.to_numpy(), models, pairs, o[o.model == tag].set_index("contrast")["diff"])


def relaxed(tag):
    """The label check's relaxed error rule, as in v4_label_check.py."""
    S = answered(tag, C.STRONG)
    qs = {q["id"]: q for q in A.read_jsonl(C.STRONG / "questions.jsonl")}

    def contained(answer, golds):
        a = f" {squad_normalize(answer)} "
        return any(g and (f" {g} " in a or a in f" {g} ") for g in map(squad_normalize, golds))

    y = np.array([bool(e and not (ok and contained(a, qs[i]["golds"]))) for e, ok, a, i in zip(S.error, S.answerable, S.answer, S.id)])
    o = pd.read_csv(A.AN / "label_check_relaxed.csv")
    return rows_for("relaxed", tag, S, y, {k: SMALL[k] for k in ("LR", "LR+nested")}, [("H4", "LR+nested", "LR")], o[o.model == tag].set_index("contrast")["diff"])


def change(tag, n_boot=2000):
    """Weaker minus original retrieval. Clusters are resampled jointly for both, as published, and both regressions refitted."""
    sets = [answered(tag, C.STRONG), answered(tag, C.OUT)]
    key = [s.dataset + "|" + s.cluster.astype(str) for s in sets]
    names = np.unique(np.concatenate(key))
    cl = [np.searchsorted(names, k) for k in key]
    ds = np.array([n.split("|")[0] for n in names])
    groups = [np.flatnonzero(ds == d) for d in np.unique(ds)]
    draw, split = np.random.default_rng(1), np.random.default_rng([1, 1])
    W = np.array([sum(np.bincount(g[draw.integers(0, len(g), len(g))], minlength=len(names)) for g in groups) for _ in range(n_boot)], float)
    au = []
    for S, c in zip(sets, cl):
        y, st = S.error.to_numpy(), S.dataset.to_numpy()
        X, out = {m: T.design(S, k) for m, k in SMALL.items()}, {m: np.empty(n_boot) for m in SMALL}
        for s in range(0, n_boot, T.CHUNK):
            count = W[s:s + T.CHUNK][:, c]
            fold = np.array([T.assign_folds(np.bincount(c, w, minlength=len(names)), split)[c] for w in count])
            for m, x in X.items():
                p = T.cross_fit(x, y.astype(float), count, fold)
                for i, w in enumerate(count):
                    ix = np.repeat(np.arange(len(S)), w.astype(int))
                    out[m][s + i] = stratified_auroc(p[i][ix], y[ix], st[ix])
        au.append((out, {m: stratified_auroc(A.crossfit(S, k, y), y, st) for m, k in SMALL.items()}))
    o = pd.read_csv(A.AN / "weak_change.csv")
    o, rows = o[o.model == tag].set_index("contrast").change, []
    for label, a, b in Z.PAIRS[3:]:
        e = (au[1][1][a] - au[1][1][b]) - (au[0][1][a] - au[0][1][b])
        assert abs(e - o[label]) < 1e-9
        lo, hi = T.normal_interval(e, (au[1][0][a] - au[1][0][b]) - (au[0][0][a] - au[0][0][b]))
        rows.append(dict(part="change", model=tag, contrast=label, diff=e, lo=lo, hi=hi))
    return rows


def merge():
    put = lambda d, n: d.to_csv(NEW / n, index=False)
    part = lambda n: pd.concat([pd.read_csv(PARTS / f"{n}_{t}.csv") for t in ("flan", "qwen")]).set_index(["model", "contrast"])

    def patch(d, new, cols, key="contrast"):
        for i, r in d.iterrows():
            if (r.model, r[key]) in new.index:
                for c in cols:
                    d.loc[i, c] = new.loc[(r.model, r[key]), c]
        return d

    def holm(d, tested):
        m = d.contrast.str.match(tested)
        d.loc[m, "p_holm"] = A.holm(d.p[m].to_numpy())
        d.loc[~m, "p"] = np.nan
        if "equivalent" in d and "lo90" in d:
            d["equivalent"] = np.maximum(-d.lo90, d.hi90) < A.MARGIN
        if "smallest_margin" in d:
            d["smallest_margin"] = np.maximum(d.lo90.abs(), d.hi90.abs())
        return d

    full = ["lo", "hi", "lo90", "hi90", "p"]
    main = pd.concat([pd.read_csv(CHECKED / f"{t}_tests.csv") for t in ("flan", "qwen")])
    main = main[(main.population == "answered") & (main.interval == "refit")].set_index(["model", "contrast"])
    d = pd.read_csv(A.AN / "main_primary.csv")
    d = patch(d, main, ["lo", "hi", "p", "equivalent"])
    d["p_holm"] = A.holm(d.p.to_numpy())
    want = np.where((d.p_holm < 0.05) & (d["diff"] > 0), "nested better", np.where(d.p_holm < 0.05, "nested worse", "inconclusive"))
    d["verdict"] = want
    put(d, "main_primary.csv")
    s = main.rename(index={"T3 LR+se10+nested - LR+se10": "S3 LR+se10+nested - LR+se10"})
    put(holm(patch(pd.read_csv(A.AN / "samples10_tests.csv"), s, full), "S[123] ").pipe(lambda d: d[d.contrast != "LR+se10 - LR"]), "samples10_tests.csv")  # that contrast was not recomputed and is not in the paper
    for w, tested in (("confirm", "C[12]"), ("weak", "W[1-5]")):
        new = pd.concat([pd.read_csv(CHECKED / f"refit_{w}_{t}.csv") for t in ("flan", "qwen")]).set_index(["model", "contrast"])
        put(holm(patch(pd.read_csv(A.AN / f"{w}_tests.csv"), new, full), tested), f"{w}_tests.csv")
    put(patch(pd.read_csv(A.AN / "weak_change.csv"), part("change"), ["lo", "hi"]), "weak_change.csv")
    for t in ("flan", "qwen"):
        o = pd.read_csv(A.AN / f"explore_{t}.csv")
        m = o.check == "5 combined"
        fixed = patch(o[m].copy(), part("explore"), ["lo", "hi"], "name")
        o.loc[m, ["lo", "hi"]] = fixed[["lo", "hi"]]
        o.loc[m & ~o.name.str.contains(" - "), ["lo", "hi"]] = np.nan  # single-model AUROCs were not recomputed and are not in the paper
        put(o, f"explore_{t}.csv")
    put(part("posthoc").reset_index(), "samples10_posthoc.csv")
    put(part("relaxed").reset_index(), "label_check_relaxed.csv")


if __name__ == "__main__":
    PARTS.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "merge":
        merge()
    else:
        _, _, name, tag = sys.argv
        pd.DataFrame(dict(change=change, explore=explore, posthoc=posthoc, relaxed=relaxed)[name](tag)).to_csv(PARTS / f"{name}_{tag}.csv", index=False)
