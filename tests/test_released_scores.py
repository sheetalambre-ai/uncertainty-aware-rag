"""The released scores carry the study's folds; they must stay complete and must never split a cluster."""
from pathlib import Path

import pandas as pd

SCORES = Path(__file__).resolve().parents[1] / "data" / "v4_scores.csv"


def test_recorded_folds_cover_answered_questions_and_keep_clusters_together():
    d = pd.read_csv(SCORES)
    assert (d.fold.isna() == d.abstain).all()
    d = d[~d.abstain]
    for _, g in d.groupby(["model", "split"]):
        assert set(g.fold) == {0, 1, 2, 3, 4}
        assert (g.groupby("cluster").fold.nunique() == 1).all()
        sizes = g.fold.value_counts()
        assert sizes.max() - sizes.min() <= 1
