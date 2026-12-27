"""Draw the label-check sample: answerable, non-yes/no questions the model answered. Signals are not shown."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import v4_analyze as A

rng, rows = np.random.default_rng(20261226), []
qs = {q["id"]: q for q in A.read_jsonl(A.OUT / "questions.jsonl")}
for tag in ("flan", "qwen"):
    d = A.load(tag, "main")
    d = d[~d.abstain & d.answerable & (d.dataset != "boolq")]
    for err, n in ((True, 60), (False, 25)):
        g = d[d.error == err]
        for i in rng.permutation(len(g))[:n]:
            r = g.iloc[i]
            rows.append(dict(model=tag, dataset=r.dataset, id=r.id, f1_error=err, stratum_size=len(g), question=qs[r.id]["q"],
                             gold=" | ".join(qs[r.id]["golds"]), answer=r.answer))
T = pd.DataFrame(rows).sample(frac=1, random_state=1).reset_index(drop=True)
T.insert(0, "item", T.index)
T.to_csv(Path(sys.argv[1]), index=False)
print(T.groupby(["model", "f1_error"]).stratum_size.first())
for r in T.itertuples():
    print(f"{r.item}. Q: {r.question[:230]}\n   G: {r.gold[:150]}\n   A: {r.answer}")
