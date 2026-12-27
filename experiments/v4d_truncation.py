"""Which answers were cut off by the token limit, and what became of them. The primary error label is unchanged (v4's rule);
this reports the cut-off answers separately, so that they are never silently counted as ordinary wrong answers.

  python experiments/v4d_truncation.py     -> analysis/v4d_checked/original_truncation.csv (v4's stored answers, read only)

An answer is cut off when the model produced as many tokens as allowed (24, or 8 for yes/no) without ending its turn. The stored
`generated_tokens` leaves out the end-of-turn token, so it equals the limit exactly in that case. v4 did not store this for its
random samples; v4d stores it for each sample (`samples_cut`).
"""
import numpy as np
import pandas as pd

import v4_analyze as A
from uncertainty_rag.config import ExperimentConfig
from uncertainty_rag.controls import squad_normalize

CAPS = {"boolean": ExperimentConfig().max_new_tokens_bool, "factoid": ExperimentConfig().max_new_tokens_extractive}


def cap(qtype):
    return CAPS["boolean" if qtype == "boolean" else "factoid"]


def contains_gold(answer, golds):
    a = f" {squad_normalize(answer)} "
    return any(squad_normalize(g) and f" {squad_normalize(g)} " in a for g in golds)


def flags(folder, tag, questions, split="main"):
    """Per question: is the main answer cut off, how many of the nine other prompts are, how many samples are (NaN if not stored)."""
    qs = {q["id"]: q for q in A.read_jsonl(questions)}
    cut = {r["id"]: r.get("samples_cut") for r in A.read_jsonl(folder / f"samples10_{tag}.jsonl")} if (folder / f"samples10_{tag}.jsonl").exists() else {}
    rows = []
    for r in A.read_jsonl(folder / f"gen_{tag}_{split}.jsonl"):
        q = qs[r["id"]]
        c = {k: o["generated_tokens"] >= cap(q["qtype"]) for k, o in r["out"].items()}
        s = cut.get(r["id"])
        rows.append(dict(id=r["id"], cut=c["nested_6"], cut_others=sum(c.values()) - c["nested_6"], cut_samples=np.nan if s is None else sum(s),
                         has_gold=contains_gold(r["out"]["nested_6"]["prediction"], q["golds"])))
    return pd.DataFrame(rows)


def outcome(df):
    """Six outcomes. `df` needs abstain, error and cut."""
    what = np.where(df.abstain, "refused", np.where(df.error, "wrong", "right"))
    return pd.Series(what, index=df.index) + np.where(df.cut, ", cut off", ", complete")


def table(tag, df):
    rows = []
    for ds, g in [("all", df)] + list(df.groupby("dataset")):
        o, wrong = outcome(g).value_counts(), g[~g.abstain & g.error]
        pct = lambda k, n: 100 * k / n if n else np.nan
        rows.append({"model": tag, "dataset": ds, "n": len(g), "cut_off": int(g.cut.sum()), "cut_off_pct": pct(g.cut.sum(), len(g))}
                    | {k: int(o.get(k, 0)) for k in (f"{a}, {b}" for a in ("right", "wrong", "refused") for b in ("complete", "cut off"))}
                    | {"pct_of_wrong_cut_off": pct(wrong.cut.sum(), len(wrong)), "wrong_cut_off_with_gold": int((wrong.cut & wrong.has_gold).sum()),
                       "other_prompts_cut_off_pct": pct(g.cut_others.sum(), 9 * len(g)), "samples_cut_off_pct": pct(g.cut_samples.sum(), 10 * len(g)) if g.cut_samples.notna().all() else np.nan})
    return rows


if __name__ == "__main__":
    import v4c_analyze as Z

    v4, out = A.ROOT / "results" / "v4", A.ROOT / "analysis" / "v4d_checked"
    out.mkdir(parents=True, exist_ok=True)
    T = pd.DataFrame([r for t in ("flan", "qwen") for r in table(t, Z.load(t, v4).merge(flags(v4, t, v4 / "questions.jsonl"), on="id", validate="1:1"))])
    T.to_csv(out / "original_truncation.csv", index=False)
    print(T.round(1).T.to_string())
