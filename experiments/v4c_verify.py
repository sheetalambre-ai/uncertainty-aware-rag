"""Recompute v4c scores from raw rows with separate code (shared: only the refusal rule), check the two samplers agree,
and run two POST HOC combined models with sample10. `--write` stores the table in analysis/v4/samples10_posthoc.csv."""
import json
import re
import string
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import v4_run  # path setup
from uncertainty_rag.metrics import is_abstention as ab

L = lambda p: [json.loads(x) for x in open(v4_run.ROOT / p, encoding="utf-8")]
norm = lambda s: re.sub(r"\b(a|an|the)\b", " ", "".join(c for c in s.lower() if c not in string.punctuation)).split()


def f1(a, b):
    a, b = norm(a), norm(b)
    if not a or not b:
        return float(a == b)
    return 2 * sum((Counter(a) & Counter(b)).values()) / (len(a) + len(b))


def ent(lab):
    p = np.array(list(Counter(lab).values())) / len(lab)
    return -(p * np.log(p)).sum()


worst = 0
for folder, table in (("v4c", "weak"), ("v4", "samples10")):
    Q = {q["id"]: q for q in L(f"results/{folder}/questions.jsonl")}
    ref = pd.read_csv(v4_run.ROOT / f"analysis/v4/{table}_auroc.csv").set_index(["model", "score"]).auroc
    for t in ("flan", "qwen"):
        ten = {r["id"]: r["samples"] for r in L(f"results/v4c/samples10_{t}.jsonl")}
        lab = {r["id"]: r["labels"] for r in L(f"results/v4c/se10_{t}.jsonl")}
        D, three, tens = defaultdict(lambda: defaultdict(list)), [], []
        for r in L(f"results/{folder}/gen_{t}_main.jsonl"):
            q, o = Q[r["id"]], r["out"]
            a = o["nested_6"]["prediction"]
            if ab(a):
                continue
            d = D[q["dataset"]]
            d["y"].append(not q["answerable"] or max(f1(a, g) for g in q["golds"]) < 0.5)
            get = lambda *c: [o[x]["prediction"] for x in c]
            S = dict(nested=get("nested_1", "nested_2", "nested_4"), a1=get("nested_1"), sample=r["samples"])
            if table == "weak":
                S |= dict(subset=get("subset_1", "subset_2", "subset_4"), perm=get("perm_0", "perm_1", "perm_2"))
            else:
                S["sample10"] = ten[r["id"]]
                d["se10"].append(ent(lab[r["id"]]))
                three += [f1(a, x) * (not ab(x)) for x in r["samples"]]
                tens += [f1(a, x) * (not ab(x)) for x in ten[r["id"]]]
            for k, xs in S.items():
                d[k].append(-np.mean([0 if ab(x) else f1(a, x) for x in xs]))
        for k in d:
            if k != "y":
                v = np.mean([roc_auc_score(x["y"], x[k]) for x in D.values()])
                worst = max(worst, abs(v - ref[t, k]))
        if tens:
            print(t, "mean agreement of a6 with a sample: original three", round(np.mean(three), 4), "new ten", round(np.mean(tens), 4))
print("largest AUROC difference", worst)
assert worst < 1e-9

import v4c_analyze as Z  # noqa: E402

A, rows = Z.A, []
for t in ("flan", "qwen"):
    S = Z.load(t, Z.C.STRONG)
    ten = {r["id"]: r["samples"] for r in L(f"results/v4c/samples10_{t}.jsonl")}
    S = S[~S.abstain].reset_index(drop=True)
    S["s10"] = [1 - np.mean([Z.agreement(a, x) for x in ten[i]]) for a, i in zip(S.answer, S.id)]
    y, st, b = S.error.to_numpy(), S.dataset.to_numpy(), A.single_depth(6)
    sc = {"LR+s10": A.crossfit(S, b + ["s10"], y), "LR+s10+a1": A.crossfit(S, b + ["s10", "a1"], y),
          "LR+s10+nested": A.crossfit(S, b + ["s10", "dis_nested"], y), "LR+nested": A.crossfit(S, b + ["dis_nested"], y)}
    bt = Z.cluster_bootstrap(sc, y, st, S.cluster.to_numpy(), 1000)
    rows += [Z.contrast(t, f"{p} - {q}", p, q, sc, bt, y, st) for p, q in
             (("LR+s10+nested", "LR+s10"), ("LR+s10+a1", "LR+s10"), ("LR+nested", "LR+s10"))]
R = pd.DataFrame(rows).drop(columns=["p", "smallest_margin", "equivalent"])
if "--write" in sys.argv:  # the stored table is published; checking must not change it
    R.to_csv(A.AN / "samples10_posthoc.csv", index=False)
print(R.round(3).to_string(index=False))
