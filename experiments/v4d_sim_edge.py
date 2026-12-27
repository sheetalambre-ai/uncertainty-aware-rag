"""Protocol check 5 at its hardest point: the true gap is exactly at the ±.03 margin, so every "near zero" and every "beyond the margin" is wrong.
Each should happen in about 5% of studies or fewer.

  python experiments/v4d_sim_edge.py   -> analysis/v4d_checked/near_zero_edge.csv
"""
from concurrent.futures import ProcessPoolExecutor

import v4d_sim as V  # first: it limits threads
import numpy as np
import pandas as pd

import v4_analyze as A
import v4d_analyze as An
import v4d_sim_rule as R
from uncertainty_rag.controls import stratified_auroc

STUDIES = 1000


def one(args):
    lam, copies, seed, draws = args
    S = V.simulate(R.group(copies), np.random.default_rng([seed, 31, copies]), nested=0.4 + lam, other=0.4)
    y, st = S.error.to_numpy(), np.unique(S.dataset, return_inverse=True)[1]
    c = {"n": S.dis_nested.to_numpy(), "s": S.dis_subset.to_numpy()}
    if not draws:
        return stratified_auroc(c["n"], y, st) - stratified_auroc(c["s"], y, st)
    b = V.fast_draws(c, y, st, S.cluster.to_numpy(), draws)
    return An.near_zero(b["n"] - b["s"])


if __name__ == "__main__":
    rows = []
    with ProcessPoolExecutor(4) as ex:
        gap = lambda lam, first: np.mean(list(ex.map(one, [(lam, 8, first + i, 0) for i in range(1000)], chunksize=50)))
        lo, hi = 0.1, 0.3  # the effect that gives a gap of .03, found on separate studies
        for _ in range(7):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if gap(mid, 10**6) < A.MARGIN else (lo, mid)
        for copies in (1, 4, 8):
            v = pd.Series(list(ex.map(one, [(mid, copies, i, 1000) for i in range(STUDIES)], chunksize=10))).value_counts(normalize=True)
            rows.append(dict(questions=len(R.group(copies)), true_gap=gap(mid, 2 * 10**6), studies=STUDIES, near_zero=v.get("near zero", 0), beyond_margin=v.get("beyond the margin", 0), unresolved=v.get("unresolved", 0)))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(A.ROOT / "analysis" / "v4d_checked" / "near_zero_edge.csv", index=False)
