"""Does protocol check 5 (near zero / beyond the margin / unresolved) make the errors it promises? No regression, so it is quick.

  python experiments/v4d_sim_rule.py   -> analysis/v4d_checked/near_zero_rule.csv
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import v4d_sim as V  # first: it limits threads
import numpy as np
import pandas as pd

import v4_analyze as A
import v4d_analyze as An
from uncertainty_rag.controls import cluster_bootstrap, stratified_auroc

STUDIES, DRAWS = 400, 400


def group(copies):
    """The real "always" questions (199 of 1,200). `copies` > 1 imitates a larger study: more clusters, same structure."""
    D = V.study_design()
    D = D[D.top_in_subsets == 3]
    return pd.concat([D.assign(cluster=D.cluster.astype(str) + f"#{i}") for i in range(copies)], ignore_index=True)


def one(args):
    lam, copies, seed, draws = args
    S = V.simulate(group(copies), np.random.default_rng([seed, copies, int(100 * lam)]), nested=0.4 + lam, other=0.4)
    y, st = S.error.to_numpy(), np.unique(S.dataset, return_inverse=True)[1]
    c = {"n": S.dis_nested.to_numpy(), "s": S.dis_subset.to_numpy()}
    gap = stratified_auroc(c["n"], y, st) - stratified_auroc(c["s"], y, st)
    if not draws:
        return gap
    b = cluster_bootstrap(c, y, st, S.cluster.to_numpy(), draws)
    d = b["n"] - b["s"]
    return gap, An.near_zero(d), *A.ci(d, 90)


if __name__ == "__main__":
    rows = []
    with ProcessPoolExecutor(8) as ex:
        for copies in (1, 4, 8):
            for lam in (0.0, 0.32, 1.0):
                truth = np.mean(list(ex.map(one, [(lam, copies, 10**6 + i, 0) for i in range(4000 // copies)], chunksize=50)))
                n = STUDIES if copies == 1 else STUDIES // 2
                R = pd.DataFrame(ex.map(one, [(lam, copies, i, DRAWS) for i in range(n)], chunksize=10), columns=["gap", "verdict", "lo", "hi"])
                v = R.verdict.value_counts(normalize=True)
                rows.append(dict(questions=len(group(copies)), true_gap=truth, studies=n, near_zero=v.get("near zero", 0), unresolved=v.get("unresolved", 0),
                                 beyond_margin=v.get("beyond the margin", 0), half_width_90=(R.hi - R.lo).mean() / 2, coverage_90=((R.lo <= truth) & (truth <= R.hi)).mean()))
                print(rows[-1], flush=True)
    out = A.ROOT / "analysis" / "v4d_checked"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "near_zero_rule.csv", index=False)
