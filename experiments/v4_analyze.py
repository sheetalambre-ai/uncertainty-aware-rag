"""Analysis for experiments/V4_PROTOCOL.md. Reads results/v4, writes analysis/v4.

  python experiments/v4_analyze.py --split main --tags flan qwen
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from uncertainty_rag.controls import agreement, auroc, cluster_bootstrap, qa_f1, stratified_auroc
from uncertainty_rag.metrics import is_abstention
from v4_run import DEPTHS, OUT, read_jsonl

AN = ROOT / "analysis" / "v4"
SIGNALS = ["nested", "subset", "perm", "sample"]
CONDS = {
    "nested": ["nested_1", "nested_2", "nested_4"],
    "subset": ["subset_1", "subset_2", "subset_4"],
    "perm": ["perm_0", "perm_1", "perm_2"],
}
GEN = ["gen_nll", "gen_token_entropy", "gen_max_entropy", "gen_min_prob", "gen_logit_margin"]
NLI = ["nli_max_entail", "nli_full_entail", "nli_max_contra"]
MARGIN = 0.03


def load(tag, split):
    qs = {q["id"]: q for q in read_jsonl(OUT / "questions.jsonl")}
    nli = {r["id"]: r["nli"] for r in read_jsonl(OUT / f"nli_{tag}_{split}.jsonl")}
    rows = []
    for r in read_jsonl(OUT / f"gen_{tag}_{split}.jsonl"):
        q, o = qs[r["id"]], r["out"]
        assert q["split"] == split.replace("confirm", "main")
        a6 = o["nested_6"]["prediction"]
        others = {s: [o[c]["prediction"] for c in cs] for s, cs in CONDS.items()}
        others["sample"] = r["samples"]
        rr = np.array(q["rerank"])
        d = dict(id=r["id"], dataset=q["dataset"], cluster=q["cluster"], answerable=q["answerable"],
                 answer=a6, abstain=is_abstention(a6))
        for s, ans in others.items():
            d[f"dis_{s}"] = 1 - np.mean([agreement(a6, x) for x in ans])
            d[f"disEM_{s}"] = 1 - np.mean([agreement(a6, x, soft=False) for x in ans])
        d["dis_last"] = 1 - agreement(a6, o["nested_4"]["prediction"])
        for s, cs in CONDS.items():
            d[f"tok_{s}"] = sum(o[c]["input_tokens"] for c in cs)
        d["tok_sample"] = 3 * o["nested_6"]["input_tokens"]
        for i, k in enumerate(DEPTHS):
            c = o[f"nested_{k}"]
            d[f"f1_{k}"] = qa_f1(c["prediction"], q["golds"], q["answerable"])
            d[f"abst_{k}"] = is_abstention(c["prediction"])
            d[f"ans_{k}"] = c["prediction"]
            d[f"tok_{k}"] = c["input_tokens"]
            d[f"gold_{k}"] = sum(q["is_gold"][:k])
            for g in GEN:
                d[f"{g}_{k}"] = c[g]
            for g in NLI:
                d[f"{g}_{k}"] = nli[r["id"]][str(k)][g]
            d[f"rr_mean_{k}"] = rr[:k].mean()
            d[f"rr_min_{k}"] = rr[:k].min()
            prev = o[f"nested_{DEPTHS[i - 1]}"]["prediction"] if i else None
            d[f"dprev_{k}"] = 1 - agreement(c["prediction"], prev) if i else 0.0
        d["rr_top"], d["rr_gap"] = rr[0], rr[0] - rr[1]
        d["error"] = d["f1_6"] < 0.5
        rows.append(d)
    return pd.DataFrame(rows)


def single_depth(k):
    return [f"{g}_{k}" for g in GEN + NLI + ["rr_mean", "rr_min"]] + ["rr_top", "rr_gap"]


def folds(df, seed=0):
    # Shuffle cluster labels so folds do not depend on file order; deterministic by seed.
    names = np.unique(df.cluster)
    m = dict(zip(names, np.random.default_rng(seed).permutation(len(names))))
    return list(GroupKFold(5).split(df, groups=df.cluster.map(m)))


def crossfit(df, cols, y):
    X = np.column_stack([df[cols].to_numpy(float), pd.get_dummies(df.dataset).to_numpy(float)])
    p = np.full(len(df), np.nan)
    for tr, te in folds(df):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        p[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def ci(x, level=95):
    return np.nanpercentile(x, [(100 - level) / 2, (100 + level) / 2])


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty(len(p))
    adj[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    return adj


def detection(tag, df, n_boot):
    """Return (AUROC table, primary contrasts, secondary contrasts)."""
    table, prim, sec = [], [], []
    for pop, sub in (("answered", df[~df.abstain]), ("all", df)):
        sub = sub.reset_index(drop=True)
        y, strata, cl = sub.error.to_numpy(), sub.dataset.to_numpy(), sub.cluster.to_numpy()
        sc = {s: sub[f"dis_{s}"].to_numpy() for s in SIGNALS}
        sc |= {f"{s} (exact)": sub[f"disEM_{s}"].to_numpy() for s in SIGNALS}
        sc |= {"last step a4 vs a6": sub.dis_last.to_numpy(), "token NLL": sub.gen_nll_6.to_numpy(),
               "NLI non-entailment": 1 - sub.nli_max_entail_6.to_numpy()}
        base = single_depth(6)
        sc["LR single-depth"] = crossfit(sub, base, y)
        for s in SIGNALS:
            sc[f"LR single-depth + {s}"] = crossfit(sub, base + [f"dis_{s}"], y)
        bt = cluster_bootstrap(sc, y, strata, cl, n_boot)
        for n, v in sc.items():
            lo, hi = ci(bt[n])
            table.append(dict(model=tag, population=pop, score=n, n=len(sub), error_rate=y.mean(),
                              auroc=stratified_auroc(v, y, strata), lo=lo, hi=hi,
                              **{d: auroc(v[strata == d], y[strata == d]) for d in np.unique(strata)}))
        pairs = [("H1 nested - subset", "nested", "subset"), ("H2 nested - perm", "nested", "perm"),
                 ("H3 nested - sample", "nested", "sample"),
                 ("H4 LR+nested - LR", "LR single-depth + nested", "LR single-depth")]
        extra = [(f"LR+{s} - LR", f"LR single-depth + {s}", "LR single-depth") for s in SIGNALS[1:]]
        for group, dst in ((pairs, prim if pop == "answered" else sec), (extra, sec)):
            for name, a, b in group:
                d = bt[a] - bt[b]
                d = d[np.isfinite(d)]
                p = min(1.0, 2 * min((np.sum(d <= 0) + 1), (np.sum(d >= 0) + 1)) / (len(d) + 1))
                l90 = ci(d, 90)
                dst.append(dict(model=tag, population=pop, contrast=name, n=len(sub),
                                diff=stratified_auroc(sc[a], y, strata) - stratified_auroc(sc[b], y, strata),
                                lo=ci(d)[0], hi=ci(d)[1], p=p,
                                equivalent=bool(l90[0] > -MARGIN and l90[1] < MARGIN)))
    return table, prim, sec


def why_disagree(tag, df):
    """When a6 differs from the top-1 answer, was that a repair or damage, and did gold arrive late?"""
    rows = []
    d = df[df.answerable]
    late = d.gold_6 > d.gold_1
    changed = [agreement(a, b, soft=False) == 0 for a, b in zip(d.ans_1, d.ans_6)]
    for name, m in (("gold arrives after k=1", late), ("no new gold after k=1", ~late)):
        for ds, g in d[m].assign(ch=np.array(changed)[m.to_numpy()]).groupby("dataset"):
            r1, r6 = g.f1_1 >= 0.5, g.f1_6 >= 0.5
            rows.append(dict(model=tag, dataset=ds, group=name, n=len(g), answer_changed=g.ch.mean(),
                             repaired=(~r1 & r6).mean(), damaged=(r1 & ~r6).mean()))
    return rows


def policies(tag, df):
    """Stopping policies. Adaptive ones pay for every prompt they issued; fixed-k pays for one."""
    rows = []
    F = np.column_stack([df[f"f1_{k}"] for k in DEPTHS])
    T = np.column_stack([df[f"tok_{k}"] for k in DEPTHS])
    cum = T.cumsum(1)
    n = np.arange(len(df))

    def add(name, stop, tokens, calls):
        rows.append(dict(model=tag, policy=name, f1=F[n, stop].mean(), tokens=tokens.mean(), calls=calls.mean(),
                         mean_k=np.array(DEPTHS)[stop].mean(),
                         **{f"f1_{d}": F[n, stop][(df.dataset == d).to_numpy()].mean() for d in sorted(set(df.dataset))}))

    for i, k in enumerate(DEPTHS):
        add(f"fixed k={k}", np.full(len(df), i), T[:, i], np.ones(len(df)))
    best = F.argmax(1)
    add("oracle depth (one call)", best, T[n, best], np.ones(len(df)))

    def run(name, go):
        stop = np.full(len(df), len(DEPTHS) - 1)
        for i in reversed(range(len(DEPTHS) - 1)):
            stop[go[:, i]] = i
        add(name, stop, cum[n, stop], stop + 1.0)

    conf = np.zeros(F.shape)
    for i, k in enumerate(DEPTHS):
        m, ok = df[f"gen_logit_margin_{k}"].to_numpy(), F[:, i] >= 0.5
        for tr, te in folds(df):
            conf[te, i] = IsotonicRegression(out_of_bounds="clip").fit(m[tr], ok[tr]).predict(m[te])
    rep = np.column_stack([df[f"dprev_{k}"] == 0 for k in DEPTHS])
    rep[:, 0] = False
    run("TASR-style (repeat and margin)", rep & (conf > 0.25))
    for label, traj in (("gate", False), ("gate + trajectory", True)):
        risk = np.column_stack([
            crossfit(df, single_depth(k) + ([f"dprev_{k}"] if traj and i else []), F[:, i] < 0.5)
            for i, k in enumerate(DEPTHS)])
        for tau in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            run(f"{label} tau={tau}", risk < tau)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="main")
    ap.add_argument("--tags", nargs="+", default=["flan", "qwen"])
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    AN.mkdir(parents=True, exist_ok=True)
    res = {k: [] for k in ("auroc", "primary", "secondary", "change", "policy", "summary")}
    for tag in a.tags:
        df = load(tag, a.split)
        t, p, s = detection(tag, df, a.boot)
        res["auroc"] += t
        res["primary"] += p
        res["secondary"] += s
        res["change"] += why_disagree(tag, df)
        res["policy"] += policies(tag, df)
        for ds, g in [("all", df)] + list(df.groupby("dataset")):
            res["summary"].append(dict(
                model=tag, dataset=ds, n=len(g), clusters=g.cluster.nunique(), abstain=g.abstain.mean(),
                **{f"f1_k{k}": g[f"f1_{k}"].mean() for k in DEPTHS},
                oracle=g[[f"f1_{k}" for k in DEPTHS]].max(axis=1).mean(),
                **{f"any_gold_k{k}": (g[f"gold_{k}"] > 0).mean() for k in DEPTHS},
                **{f"tok_{s}": g[f"tok_{s}"].mean() for s in SIGNALS},
                **{f"never_disagrees_{s}": (g[f"dis_{s}"] == 0).mean() for s in SIGNALS}))
    pr = pd.DataFrame(res["primary"])
    pr["p_holm"] = holm(pr.p)
    pr["verdict"] = np.where(pr.p_holm < 0.05, np.where(pr["diff"] > 0, "nested better", "nested worse"),
                             np.where(pr.equivalent, "practically equivalent", "inconclusive"))
    res["primary"] = pr
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 200)
    for k, v in res.items():
        d = pd.DataFrame(v)
        d.to_csv(AN / f"{a.split}_{k}.csv", index=False)
        print(f"\n== {k}\n{d.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
