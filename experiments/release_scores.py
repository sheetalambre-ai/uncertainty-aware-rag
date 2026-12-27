"""Write data/v4_scores.csv: one row per question and model, numbers only (no question, passage or answer text).

  python experiments/release_scores.py        (needs the raw answers in results/v4)

Article titles are replaced by integer codes in the same sort order, so bootstrap draws stay identical.
`fold` records the study's cross-validation folds: GroupKFold breaks ties with an unstable sort, so other NumPy builds give
other folds. Run this with the study's versions (NumPy 1.26.4, scikit-learn 1.4.2).
"""
import numpy as np
import pandas as pd

import v4_analyze as A
from uncertainty_rag.controls import agreement

KEEP = ["model", "split", "dataset", "id", "cluster", "answerable", "abstain", "fold", "f1_1", "f1_6", "error",
        *(f"dis_{s}" for s in A.SIGNALS), "dis_top1", "dis_other", *A.single_depth(6)]

parts = []
for tag in ("flan", "qwen"):
    for split in ("main", "confirm"):
        d = A.load(tag, split).assign(model=tag, split=split)
        d["dis_top1"] = [1 - agreement(a, b) for a, b in zip(d.answer, d.ans_1)]
        answered = d[~d.abstain]
        d["fold"] = pd.array([pd.NA] * len(d), dtype="Int64")
        for f, (_, te) in enumerate(A.folds(answered)):
            d.loc[answered.index[te], "fold"] = f
        parts.append(d)
df = pd.concat(parts, ignore_index=True)
answers = {(m, i): a for m, i, a in zip(df.model, df.id, df.answer)}
other = {"flan": "qwen", "qwen": "flan"}
df["dis_other"] = [1 - agreement(a, answers[other[m], i]) for m, i, a in zip(df.model, df.id, df.answer)]
df["cluster"] = np.unique(df.cluster.to_numpy(str), return_inverse=True)[1]
path = A.ROOT / "data" / "v4_scores.csv"
path.parent.mkdir(exist_ok=True)
df[KEEP].to_csv(path, index=False, lineterminator="\n")
print(f"{path.relative_to(A.ROOT)}: {len(df)} rows, {path.stat().st_size / 1e6:.1f} MB")
