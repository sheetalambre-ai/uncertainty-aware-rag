import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from v4c_run import bm25, cluster_answers, entropy  # noqa: E402


def test_bm25_matches_formula_written_out_by_hand():
    rng = np.random.default_rng(0)
    docs = [" ".join(f"w{i}" for i in rng.integers(0, 30, rng.integers(5, 40))) for _ in range(60)]
    toks = [re.findall(r"\w+", d) for d in docs]
    avg = sum(map(len, toks)) / len(toks)
    for q in ("w1 w2 w3", "w5 w5 w29 unseen"):
        want = []
        for t in toks:
            c, s = Counter(t), 0.0
            for w in set(q.split()):
                n = sum(w in x for x in toks)
                s += math.log(1 + (60 - n + 0.5) / (n + 0.5)) * c[w] * 2.5 / (c[w] + 1.5 * (0.25 + 0.75 * len(t) / avg)) if n else 0
            want.append(s)
        top, val = bm25(docs, [q], 6)
        assert np.allclose(val[0], sorted(want, reverse=True)[:6])
        assert np.allclose([want[i] for i in top[0]], val[0])


def test_semantic_clusters_and_entropy():
    lab = cluster_answers(["paris", "paris france", "rome", "paris"], lambda a, b: {a, b} == {"paris", "paris france"})
    assert lab == [0, 0, 1, 0]
    assert math.isclose(entropy(lab), -(0.75 * math.log(0.75) + 0.25 * math.log(0.25)))
    assert entropy([0] * 10) == 0
