"""End to end on made-up answers: raw rows -> parsing and scoring -> analysis -> combined tables, with the study's real code.

  python experiments/v4d_sim_e2e.py write            five invented "models" -> results/v4d_sim/e2e (never results/v4d)
  python experiments/v4d_sim_e2e.py model <tag>      analyse one (safe to run in parallel)
  python experiments/v4d_sim_e2e.py check            combine, and compare every table with what was planted

Only the two neural steps are replaced: the NLI scores are invented, and semantic entropy uses exact text matching.
"""
import json
import sys

import v4d_sim as V  # first: it limits threads
import numpy as np
import pandas as pd

import v4_analyze as A
import v4c_run as C
import v4d_analyze as An
import v4d_models as M
import v4d_run as D
import v4d_truncation as K
from uncertainty_rag.controls import agreement

ROOT = V.OUT / "e2e"
TABLES = ROOT / "tables"
# (nested, other): what an error adds to the log-odds of disagreement, as in v4d_sim.simulate
PLANTED = {"llama32": (0.0, 0.0), "qwen3": (0.5, 0.2), "gemma3": (1.3, 0.4), "phi4mini": (1.0, 1.0), "qwen25new": (1.3, 0.4)}
CUT = 0.10  # share of wrong, answerable, open questions whose answer is cut off


def plant(tag):
    """Raw rows for one invented model, and the values the analysis should find again."""
    nested, other = PLANTED[tag]
    rng = np.random.default_rng([7, sum(map(ord, tag))])
    qs = D.questions("main")
    Q = pd.DataFrame([dict(id=q["id"], dataset=q["dataset"], cluster=q["cluster"]) for q in qs])
    S, parts = V.simulate(Q, rng, nested, other, parts=True)
    s = M.MODELS[tag]
    made = dict(tag=tag, repo=s.repo, revision=s.revision, precision="bf16", gpu="simulated", torch="0", transformers="0")
    rows, truth, nli = [], [], {}
    for i, q in enumerate(qs):
        yn, wrong = q["qtype"] == "boolean", bool(S.error[i])
        refused = not wrong and not q["answerable"]
        cut = wrong and q["answerable"] and not yn and rng.random() < CUT
        gold = q["golds"][0] if q["golds"] else ""
        if refused:
            a6 = "unknown"
        elif yn:
            a6 = {"yes": "no", "no": "yes"}[gold] if wrong else gold
        else:
            a6 = f"zq{i}wrong" if wrong else gold
        text = " ".join([a6] + ["filler"] * 23) if cut else a6
        flip = {"yes": "no", "no": "yes"}.get(a6, f"zq{i}other")
        n = K.cap(q["qtype"])
        cell = lambda t, c: dict(raw_text=t, input_tokens=100, generated_tokens=n if c else min(n - 1, 3)) | {g: float(S[f"{g}_6"][i]) for g in A.GEN}
        out = {"nested_6": cell(text, cut)}
        for sig, conds in A.CONDS.items():
            for j, c in enumerate(conds):
                out[c] = cell(flip if parts[sig][j, i] else text, False)
        dis = [bool(parts["sample"][j, i]) for j in range(3)] + list(rng.random(7) < 0.4)
        rows.append(dict(id=q["id"], made_by=made, out=out, samples_raw=[flip if d else text for d in dis], samples_cut=[bool(cut and not d) for d in dis]))
        nli[q["id"]] = {str(k): {g: float(S[f"{g}_6"][i]) for g in A.NLI} for k in A.DEPTHS}
        truth.append(dict(id=q["id"], abstain=refused, cut=cut, sample10=np.mean(dis)) | {f"dis_{g}": S[f"dis_{g}"][i] for g in A.SIGNALS})
    T = pd.DataFrame(truth)
    # A refusal is right or wrong by v4's rule, not by the planted label.
    T["error"] = S.error.to_numpy()
    return rows, T, nli


def redirect():
    D.OUT, An.AN = ROOT, TABLES
    TABLES.mkdir(parents=True, exist_ok=True)


def write():
    import shutil

    redirect()
    shutil.copyfile(D.STRONG / "questions.jsonl", ROOT / "questions.jsonl")
    for tag in PLANTED:
        rows, T, nli = plant(tag)
        D.check_rows(rows, tag, "main")
        (ROOT / f"gen_{tag}_raw_main.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        T.to_csv(ROOT / f"truth_{tag}.csv", index=False)
        dump = lambda path, rs: path.write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
        D.R.nli = lambda name, split, nli=nli: dump(ROOT / f"nli_{name}_{split}.jsonl", [dict(id=i, nli=v) for i, v in nli.items()])
        D.C.semantic = lambda name: dump(ROOT / f"se10_{name}.jsonl", [dict(id=r["id"], se=C.entropy(C.cluster_answers(r["samples"], lambda a, b: False)))
                                                                      for r in A.read_jsonl(ROOT / f"samples10_{name}.jsonl")])
        D.score(tag, "main")


def model(tag):
    redirect()
    for k, v in An.one(tag).items():
        v.to_csv(TABLES / f"{tag}_{k}.csv", index=False)


def check():
    redirect()
    An.B = 200
    out = An.combine()
    for k, v in out.items():
        v.to_csv(TABLES / f"all_{k}.csv", index=False)
    for tag in PLANTED:
        got, T = An.load(tag).set_index("id"), pd.read_csv(ROOT / f"truth_{tag}.csv").set_index("id")
        T = T.loc[got.index]
        diff = max(np.abs(got[c] - T[c]).max() for c in [f"dis_{s}" for s in A.SIGNALS] + ["sample10"])
        tr = pd.read_csv(TABLES / f"{tag}_truncation.csv").iloc[0]
        ok = dict(signals=diff < 1e-12, errors=(got.error == T.error).all(), refusals=(got.abstain == T.abstain).all(), cut=(got.cut == T.cut).all(), cut_table=tr.cut_off == T.cut.sum() == tr["wrong, cut off"])
        print(tag, {k: bool(v) for k, v in ok.items()})
        assert all(ok.values()), tag
    T = out["tests"]
    print(T[(T.population == "answered") & T.model.isin(list(PLANTED)) & T.contrast.str.match("[HE]")][["model", "contrast", "n", "diff", "lo", "hi", "p", "p_holm", "equivalent", "interval"]].round(4).to_string(index=False))
    print(out["top"][out["top"].model.isin(list(PLANTED)) & (out["top"].top_in_subsets == "always")].round(3).to_string(index=False))


if __name__ == "__main__":
    dict(write=write, model=model, check=check)[sys.argv[1]](*sys.argv[2:])
