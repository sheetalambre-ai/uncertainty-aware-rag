"""Check v4e from its raw answers with code separate from v4e_analyze.py (shared: only the refusal rule). Writes nothing.

Checks that every row is complete, in range and drawn as planned, then recomputes the E1 and E3 estimates.
"""
import json
import re
import string
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import v4_run  # path setup
from uncertainty_rag.metrics import is_abstention as refused


def lines(p):
    return [json.loads(x) for x in open(v4_run.ROOT / p, encoding="utf-8")]


def words(s):
    return re.sub(r"\b(a|an|the)\b", " ", "".join(c for c in s.lower() if c not in string.punctuation)).split()


def f1(a, b):
    a, b = words(a), words(b)
    if not a or not b:
        return float(a == b)
    return 2 * sum((Counter(a) & Counter(b)).values()) / (len(a) + len(b))


def disagreement(a, others):
    return -np.mean([0 if refused(x) else f1(a, x) for x in others])


def main():
    Q = {q["id"]: q for q in lines("results/v4/questions.jsonl") if q["split"] != "pilot"}
    table = pd.read_csv(v4_run.ROOT / "analysis/v4e/tests.csv").set_index(["model", "contrast"])["diff"]
    worst = 0
    for tag in ("flan", "qwen"):
        new = lines(f"results/v4e/gen_{tag}.jsonl")
        assert len(new) == 1800 and {r["id"] for r in new} == set(Q), "missing or repeated questions"
        for r in new:
            two, four = r["sets"]
            assert two[0] == four[0] == 0 and set(two) < set(four) and len(two) == 2 and len(four) == 4 and max(four) <= 5
            assert two != [0, 1] and four != [0, 1, 2, 3] and four == sorted(four)
            assert all(o["prediction"].strip() for o in r["out"].values()), "blank answer"
        new = {r["id"]: r["out"] for r in new}
        D = defaultdict(lambda: defaultdict(list))
        for r in lines(f"results/v4/gen_{tag}_main.jsonl") + lines(f"results/v4/gen_{tag}_confirm.jsonl"):
            q, o = Q[r["id"]], {k: v["prediction"] for k, v in r["out"].items()}
            a, d = o["nested_6"], D[q["dataset"]]
            if refused(a):
                continue
            anchored = [new[r["id"]][f"anchored_{k}"]["prediction"] for k in (2, 4)]
            d["y"].append(not q["answerable"] or max(f1(a, g) for g in q["golds"]) < 0.5)
            d["nested"].append(disagreement(a, [o[f"nested_{k}"] for k in (1, 2, 4)]))
            d["anchored"].append(disagreement(a, [o["nested_1"], *anchored]))
            d["subset"].append(disagreement(a, [o[f"subset_{k}"] for k in (1, 2, 4)]))
        auc = {k: np.mean([roc_auc_score(x["y"], x[k]) for x in D.values()]) for k in ("nested", "anchored", "subset")}
        for name, a, b in (("E1 nested - anchored", "nested", "anchored"), ("E3 anchored - subset", "anchored", "subset")):
            worst = max(worst, abs(auc[a] - auc[b] - table[tag, name]))
    print("rows complete; largest difference from the published estimates", worst)
    assert worst < 1e-9


if __name__ == "__main__":
    main()
