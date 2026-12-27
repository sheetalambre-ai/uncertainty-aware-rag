"""Analysis for V4D_PROTOCOL.md. Written before any v4d answer to a main question. Reuses the v4 and v4c analysis code.

  python experiments/v4d_analyze.py model qwen3    -> analysis/v4d/qwen3_*.csv   (one model; safe to run in parallel)
  python experiments/v4d_analyze.py combine        -> analysis/v4d/all_*.csv     (corrections and cross-model tables)
  python experiments/v4d_analyze.py model qwen --original   -> self-check on v4 data, writes nothing
  ... --out <folder>                               -> write there instead (used for the comparison of old and new intervals)

Contrasts of plain signals use v4's percentile interval. Contrasts that involve a fitted regression use the estimate -/+ z times the
standard error of a bootstrap that refits the regression in every draw (v4d_stats.py; reasons and tests in STATS_VALIDATION_REPORT.md).
"""
import sys

import numpy as np
import pandas as pd

import v4_analyze as A
import v4c_analyze as Z
import v4d_models as M
import v4d_run as D
import v4d_stats as T4
import v4d_truncation as C4
from uncertainty_rag.controls import cluster_bootstrap, stratified_auroc

AN = A.ROOT / "analysis" / "v4d"
B = 2000
ORIGINAL = ["flan", "qwen"]
PAIRS = [("H1 nested - subset", "nested", "subset"), ("H2 nested - perm", "nested", "perm"), ("H3 nested - sample", "nested", "sample"),
         ("H4 LR+nested - LR", "LR+nested", "LR"), ("T1 LR+a1 - LR", "LR+a1", "LR"), ("T2 nested - sample10", "nested", "sample10"),
         ("T3 LR+se10+nested - LR+se10", "LR+se10+nested", "LR+se10"), ("E LR+nested - LR+a1", "LR+nested", "LR+a1")]
BASE = A.single_depth(6)
FITTED = {"LR": BASE, "LR+nested": BASE + ["dis_nested"], "LR+a1": BASE + ["a1"], "LR+se10": BASE + ["se10"],
          "LR+se10+nested": BASE + ["se10", "dis_nested"]}


def bootstrap(S, sc, n_boot):
    return T4.refit_bootstrap(S, {k: v for k, v in sc.items() if k not in FITTED}, {k: FITTED[k] for k in sc if k in FITTED},
                              S.error.to_numpy(), n_boot)


def contrast(tag, name, a, b, sc, bt, y, st):
    r = Z.contrast(tag, name, a, b, sc, bt, y, st) | {"interval": "percentile"}
    if a in FITTED or b in FITTED:
        d = bt[a] - bt[b]
        (lo, hi), (lo90, hi90) = T4.normal_interval(r["diff"], d), T4.normal_interval(r["diff"], d, 90)
        m = max(abs(lo90), abs(hi90))
        r |= dict(lo=lo, hi=hi, lo90=lo90, hi90=hi90, p=T4.normal_p(r["diff"], d), smallest_margin=m, equivalent=bool(m < A.MARGIN), interval="refit")
    return r


def scores_table(tag, sc, bt, y, st):
    rows = Z.scores_table(tag, sc, bt, y, st)
    for r in rows:
        if r["score"] in FITTED:
            r["lo"], r["hi"] = T4.normal_interval(r["auroc"], bt[r["score"]])
    return rows


def near_zero(draws, margin=A.MARGIN):
    """Protocol check 5. Three outcomes, so that a wide interval is never read as "near zero"."""
    lo, hi = A.ci(draws, 90)
    if -margin < lo and hi < margin:
        return "near zero"
    return "beyond the margin" if lo > margin or hi < -margin else "unresolved"


def load(tag):
    old = tag in ORIGINAL
    df = Z.load(tag, D.STRONG if old else D.OUT)
    extra = A.ROOT / "results" / "v4c" if old else D.OUT
    ten = {r["id"]: r["samples"] for r in A.read_jsonl(extra / f"samples10_{tag}.jsonl")}
    se = {r["id"]: r["se"] for r in A.read_jsonl(extra / f"se10_{tag}.jsonl")}
    df["sample10"] = [1 - np.mean([Z.agreement(a, x) for x in ten[i]]) for a, i in zip(df.answer, df.id)]
    df["se10"] = df.id.map(se)
    top = {q["id"]: sum(0 in s for s in q["subsets"]) for q in A.read_jsonl(D.STRONG / "questions.jsonl")}
    folder = D.STRONG if old else D.OUT
    df = df.merge(C4.flags(folder, tag, folder / "questions.jsonl"), on="id", validate="1:1")
    df["top_in_subsets"] = df.id.map(top)  # how many of the three random subsets contain the top passage
    assert len(df) == 1200 and df.se10.notna().all() and (df.groupby("dataset").size() == 400).all()
    return df


def scores(S):
    sc, y = Z.signals(S), S.error.to_numpy()
    sc |= {"sample10": S.sample10.to_numpy(), "se10": S.se10.to_numpy()} | {k: A.crossfit(S, FITTED[k], y) for k in ("LR+se10", "LR+se10+nested")}
    return sc


def top_split(tag, S):
    """Nested - subset by how often the random subsets contain the top passage (random by design). Descriptive."""
    rows, draws = [], {}
    for name, lo, hi in (("never", 0, 0), ("sometimes", 1, 2), ("always", 3, 3)):
        T = S[S.top_in_subsets.between(lo, hi)].reset_index(drop=True)
        y, st = T.error.to_numpy(), T.dataset.to_numpy()
        c = {"nested": T.dis_nested.to_numpy(), "subset": T.dis_subset.to_numpy()}
        b = cluster_bootstrap(c, y, st, T.cluster.to_numpy(), B)
        draws[name] = b["nested"] - b["subset"]
        f = {k: stratified_auroc(v, y, st) for k, v in c.items()}
        rows.append(dict(model=tag, top_in_subsets=name, n=len(T), **f, diff=f["nested"] - f["subset"], lo=A.ci(draws[name])[0], hi=A.ci(draws[name])[1],
                         lo90=A.ci(draws[name], 90)[0], hi90=A.ci(draws[name], 90)[1], near_zero=near_zero(draws[name])))
    d = draws["never"] - draws["always"]  # groups hold different questions, resampled separately
    rows.append(dict(model=tag, top_in_subsets="never minus always", n=np.nan, diff=rows[0]["diff"] - rows[2]["diff"], lo=A.ci(d)[0], hi=A.ci(d)[1]))
    return rows


def subgroup(tag, S, keep):
    """The planned contrasts on some of the questions, with the regressions refitted. Descriptive: no corrected p-value."""
    T = S[keep].reset_index(drop=True)
    y, st, sc = T.error.to_numpy(), T.dataset.to_numpy(), scores(T)
    b = bootstrap(T, sc, B)
    rows = [contrast(tag, n, p, q, sc, b, y, st) for n, p, q in PAIRS]
    return [{k: v for k, v in r.items() if k not in ("p", "equivalent")} for r in rows]


def one(tag):
    df = load(tag)
    out = dict(tests=[], auroc=[], summary=[], rank1=[])
    ans = df[~df.abstain].reset_index(drop=True)
    out["top"], out["noboolq"] = top_split(tag, ans), subgroup(tag, ans, ans.dataset != "boolq")
    out["truncation"], out["nocut"] = C4.table(tag, df), subgroup(tag, ans, ~ans.cut)
    for pop, sub in (("answered", df[~df.abstain]), ("all", df)):
        S = sub.reset_index(drop=True)
        y, st, sc = S.error.to_numpy(), S.dataset.to_numpy(), scores(S)
        bt = bootstrap(S, sc, B)
        out["auroc"] += [r | {"population": pop} for r in scores_table(tag, sc, bt, y, st)]
        out["tests"] += [contrast(tag, n, a, b, sc, bt, y, st) | {"population": pop} for n, a, b in PAIRS]
        if pop == "answered":
            for name, m in (("gold at rank 1", S.gold_1 > 0), ("gold not at rank 1", S.gold_1 == 0)):
                T = S[S.answerable & m].reset_index(drop=True)
                ty, ts = T.error.to_numpy(), T.dataset.to_numpy()
                c = {"nested": T.dis_nested.to_numpy(), "a1": T.a1.to_numpy(), "subset": T.dis_subset.to_numpy(),
                     "sample10": T.sample10.to_numpy(), "token NLL": T.gen_nll_6.to_numpy()}
                b = cluster_bootstrap(c, ty, ts, T.cluster.to_numpy(), B)
                out["rank1"] += [r | {"group": name} for r in Z.scores_table(tag, c, b, ty, ts)]
    for ds, g in [("all", df)] + list(df.groupby("dataset")):
        ans, un = g[g.answerable], g[~g.answerable]
        out["summary"].append(dict(
            model=tag, dataset=ds, n=len(g), f1=g.f1_6.mean(), refusals=g.abstain.mean(), refuse_answerable=ans.abstain.mean(),
            says_yes=(g.answer[~g.abstain] == "yes").mean() if ds == "boolq" else np.nan, refuse_unanswerable=un.abstain.mean() if len(un) else np.nan, error_answered=g[~g.abstain].error.mean(),
            **{f"f1_k{k}": g[f"f1_{k}"].mean() for k in A.DEPTHS}, top1_same_as_a6=(g.a1 == 0).mean(),
            **{f"tok_{s}": g[f"tok_{s}"].mean() for s in A.SIGNALS}, tok_a1=g.tok_1.mean(), tok_a6=g.tok_6.mean()))
    out["policy"] = A.policies(tag, df)
    return {k: pd.DataFrame(v) for k, v in out.items()}


def combine():
    read = lambda k, tags: pd.concat([pd.read_csv(AN / f"{t}_{k}.csv") for t in tags], ignore_index=True)
    done = [t for t in M.MODELS if (AN / f"{t}_tests.csv").exists()]
    new = [t for t in M.PLANNED if t in done]
    tags = ORIGINAL + new + [t for t in done if M.MODELS[t].control]
    T = read("tests", tags)
    T["p_holm"] = np.nan
    for letter, k in (("H", 4), ("T", 3)):
        m = T.model.isin(new) & (T.population == "answered") & T.contrast.str.startswith(letter)
        missing = k * (len(M.PLANNED) - len(new))
        T.loc[m, "p_holm"] = A.holm(np.r_[T.p[m], np.ones(missing)])[: int(m.sum())]
    T.loc[T.contrast.str.startswith("E") | (T.population == "all") | ~T.model.isin(new), "p"] = np.nan
    out = dict(tests=T, **{k: read(k, tags) for k in ("auroc", "summary", "rank1", "policy", "top", "noboolq", "truncation", "nocut")})

    # Refusal check: identical questions for every model.
    F = {t: load(t) for t in ORIGINAL + new}
    common = set.intersection(*[set(d.id[~d.abstain]) for d in F.values()])
    rows = []
    for t, d in F.items():
        S = d[d.id.isin(common)].reset_index(drop=True)
        y, st, sc = S.error.to_numpy(), S.dataset.to_numpy(), Z.signals(S)
        bt = bootstrap(S, sc, 1000)
        rows += [contrast(t, n, a, b, sc, bt, y, st) | {"error_rate": y.mean()} for n, a, b in PAIRS[:5] + PAIRS[-1:]]
    out["common"] = pd.DataFrame(rows).drop(columns=["p", "equivalent"])

    # Setup check: v4 Qwen against the same weights in the v4d setup.
    if "qwen25new" in done:
        a, b = F["qwen"].set_index("id"), load("qwen25new").set_index("id").loc[F["qwen"].id]
        w = T[(T.population == "answered") & T.model.isin(["qwen", "qwen25new"])].pivot(index="contrast", columns="model", values="diff")
        w["change"] = w.qwen25new - w.qwen
        w["same_answer_rate"] = np.mean([Z.agreement(x, y, soft=False) for x, y in zip(a.answer, b.answer)])
        w["same_error_label"] = (a.error == b.error).mean()
        out["setup"] = w.reset_index()
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 300)
    if "--out" in sys.argv:
        AN = A.ROOT / sys.argv[sys.argv.index("--out") + 1]
    AN.mkdir(parents=True, exist_ok=True)
    res, name = (combine(), "all") if sys.argv[1] == "combine" else (one(sys.argv[2]), sys.argv[2])
    for k, v in res.items():
        if "--original" not in sys.argv or "--save" in sys.argv or "--out" in sys.argv:
            v.to_csv(AN / f"{name}_{k}.csv", index=False)
        print(f"\n== {k}\n{v.round(3).to_string(index=False)}")
