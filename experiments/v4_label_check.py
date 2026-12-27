"""Label check. POST HOC. Judgements were made by an AI assistant (Claude), blind to every signal value, from question,
gold and answer only; `human_label` is left blank for a person to fill in. The stratum was not shown on the reading list.

  python experiments/v4_label_check.py results/v4c/label_sample.csv
"""
import sys

import numpy as np
import pandas as pd

import v4_analyze as A
from uncertainty_rag.controls import cluster_bootstrap, qa_f1, squad_normalize, stratified_auroc

RIGHT = """4 12 14 16 17 19 22 24 28 31 35 36 41 43 45 51 53 54 56 65 67 70 71 72 73 76 78 79 81 82 83 89 95 98 100 102 107
109 113 117 118 119 121 125 128 130 135 136 140 145 146 148 152 155 159 161 164 167 168"""
BORDERLINE = "10 13 61 64 91 105 120 139 141 154 163"
right, border = ({int(x) for x in s.split()} for s in (RIGHT, BORDERLINE))

T = pd.read_csv(sys.argv[1])
T["ai_label"] = ["right" if i in right else "borderline" if i in border else "wrong" for i in T.item]


def contained(answer, golds):
    a = f" {squad_normalize(answer)} "
    return any(g and (f" {g} " in a or a in f" {g} ") for g in map(squad_normalize, golds))


T["relaxed_error"] = [e and not contained(a, str(g).split(" | ")) for e, a, g in zip(T.f1_error, T.answer, T.gold)]
rows = []
for (m, e), g in T.groupby(["model", "f1_error"]):
    rows.append(dict(model=m, f1_label="error" if e else "correct", sampled=len(g), stratum=g.stratum_size.iloc[0],
                     **g.ai_label.value_counts().reindex(["right", "borderline", "wrong"], fill_value=0),
                     still_error_relaxed=int(g.relaxed_error.sum()),
                     right_but_error_relaxed=int((g.relaxed_error & (g.ai_label == "right")).sum()),
                     wrong_but_ok_relaxed=int((~g.relaxed_error & (g.ai_label == "wrong")).sum())))
rows = pd.DataFrame(rows)
# Questions and golds are dataset text, so only ids and judgements go to the tracked folder.
T.assign(human_label="")[["item", "model", "dataset", "id", "f1_error", "relaxed_error", "ai_label", "human_label"]].to_csv(
    A.AN / "label_check_items.csv", index=False)
rows.to_csv(A.AN / "label_check.csv", index=False)
print(rows.to_string(index=False))

out = []
qs = {q["id"]: q for q in A.read_jsonl(A.OUT / "questions.jsonl")}
for tag in ("flan", "qwen"):
    S = A.load(tag, "main")
    S = S[~S.abstain].reset_index(drop=True)
    y = np.array([e and not (ok and contained(a, qs[i]["golds"])) for e, ok, a, i in zip(S.error, S.answerable, S.answer, S.id)])
    st, b = S.dataset.to_numpy(), A.single_depth(6)
    sc = {s: S[f"dis_{s}"].to_numpy() for s in A.SIGNALS}
    sc |= {"LR": A.crossfit(S, b, y), "LR+nested": A.crossfit(S, b + ["dis_nested"], y)}
    bt = cluster_bootstrap(sc, y, st, S.cluster.to_numpy(), 1000)
    for n, p, q in (("H1", "nested", "subset"), ("H2", "nested", "perm"), ("H3", "nested", "sample"), ("H4", "LR+nested", "LR")):
        lo, hi = A.ci(bt[p] - bt[q])
        out.append(dict(model=tag, contrast=n, relabelled=int(S.error.sum() - y.sum()), nested_auroc=stratified_auroc(sc["nested"], y, st),
                        diff=stratified_auroc(sc[p], y, st) - stratified_auroc(sc[q], y, st), lo=lo, hi=hi))
out = pd.DataFrame(out)
out.to_csv(A.AN / "label_check_relaxed.csv", index=False)
print(out.round(3).to_string(index=False))
