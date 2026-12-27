"""Recompute v4 headline numbers from raw rows with separate code (no imports from this project)."""
import json, re, string
from collections import Counter, defaultdict
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

def L(p): return [json.loads(x) for x in open(p, encoding="utf-8")]
def norm(s): return re.sub(r"\b(a|an|the)\b", " ", "".join(c for c in s.lower() if c not in string.punctuation)).split()
def f1(a, b):
    a, b = norm(a), norm(b)
    if not a or not b: return float(a == b)
    n = sum((Counter(a) & Counter(b)).values())
    return 2 * n / (len(a) + len(b))
Q = {q["id"]: q for q in L("results/v4/questions.jsonl")}
A = pd.read_csv("analysis/v4/main_auroc.csv"); A = A[A.population == "answered"]
from uncertainty_rag.metrics import is_abstention as ab  # the one shared rule: what counts as a refusal
worst = 0
for t in ("flan", "qwen"):
    D = defaultdict(lambda: defaultdict(list)); refusals = Counter()
    for r in L(f"results/v4/gen_{t}_main.jsonl"):
        q, o = Q[r["id"]], r["out"]; a = o["nested_6"]["prediction"]
        for c in o.values():
            if ab(c["prediction"]): refusals[c["prediction"].lower().strip()] += 1
        if ab(a): continue
        d = D[q["dataset"]]
        d["y"].append(not q["answerable"] or max(f1(a, g) for g in q["golds"]) < .5)
        for s, cs in dict(nested=["nested_1", "nested_2", "nested_4"], subset=["subset_1", "subset_2", "subset_4"],
                          perm=["perm_0", "perm_1", "perm_2"], sample=None).items():
            xs = r["samples"] if cs is None else [o[c]["prediction"] for c in cs]
            d[s].append(-np.mean([0 if ab(x) else f1(a, x) for x in xs]))
    for s in ("nested", "subset", "perm", "sample"):
        v = np.mean([roc_auc_score(d["y"], d[s]) for d in D.values()])
        ref = A[(A.model == t) & (A.score == s)].auroc.item(); worst = max(worst, abs(v - ref))
        print(t, s, round(v, 4), round(ref, 4))
    print(t, "refusal strings:", refusals.most_common(12))
print("largest difference", worst); assert worst < 1e-9
