"""Passage sets, folds and verdict rule of the anchored-control study (no models or raw answers needed)."""
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import v4e_analyze as Z  # noqa: E402
import v4e_run as E  # noqa: E402


def test_anchored_sets_keep_the_top_passage_and_never_equal_the_prefix():
    pairs = Counter()
    for i in range(3000):
        two, four = E.anchored_sets(f"q{i}")
        assert two[0] == four[0] == 0 and set(two) < set(four) and len(four) == len(set(four)) == 4
        assert two == sorted(two) and four == sorted(four) and max(four) < 6
        assert two != [0, 1] and four != [0, 1, 2, 3]
        pairs[two[1]] += 1
    assert set(pairs) == {2, 3, 4, 5}
    assert E.anchored_sets("q1") == E.anchored_sets("q1")


def test_folds_keep_clusters_together_and_are_balanced():
    S = pd.DataFrame({"cluster": [f"c{i // 3}" for i in range(300)]})
    f = Z.fixed_folds(S)
    assert (S.assign(f=f).groupby("cluster").f.nunique() == 1).all()
    assert Counter(f).values() and max(Counter(f).values()) == min(Counter(f).values()) == 60


def test_verdict_never_calls_a_wide_interval_equivalent():
    def v(diff, lo90, hi90, p):
        return Z.verdict(pd.Series({"diff": diff, "lo90": lo90, "hi90": hi90, "p_holm": p}))

    assert v(0.01, -0.02, 0.04, 0.4) == "inconclusive"
    assert v(0.01, -0.01, 0.025, 0.4) == "equivalent within .03"
    assert v(0.06, 0.04, 0.08, 0.001) == "first higher"
    assert v(0.02, 0.01, 0.028, 0.01) == "first higher (but within +/-.03)"
    assert v(0.0, -0.01, 0.01, float("nan")) == "equivalent within .03"
