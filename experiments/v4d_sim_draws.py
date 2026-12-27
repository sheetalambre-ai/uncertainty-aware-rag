"""Are the H1 intervals (plain signals, nothing fitted) sound, or do the simulations only look off because they used 150 draws?
The same simulated studies are judged with 150 and with 2,000 draws; the real analysis uses 2,000.

  python experiments/v4d_sim_draws.py   -> analysis/v4d_checked/signal_interval_draws.csv
"""
from concurrent.futures import ProcessPoolExecutor

import v4d_sim as V  # first: it limits threads
import numpy as np
import pandas as pd

import v4_analyze as A
from uncertainty_rag.controls import cluster_bootstrap, stratified_auroc

STUDIES = 2000
# nested and subset have the same distribution in all of these, so the true gap is exactly zero
NAMES = ["null", "signals_equal", "null_mixed", "null_n150", "null_noisy", "null_strong_base"]


def one(args):
    name, seed = args
    per, kw = V.SCENARIOS[name]
    S = V.simulate(V.study_design(per), np.random.default_rng([seed, 555, sum(map(ord, name))]), **kw)
    y, st = S.error.to_numpy(), np.unique(S.dataset, return_inverse=True)[1]
    c = {"n": S.dis_nested.to_numpy(), "s": S.dis_subset.to_numpy()}
    gap = stratified_auroc(c["n"], y, st) - stratified_auroc(c["s"], y, st)
    cl = S.cluster.to_numpy()
    f = V.fast_draws(c, y, st, cl, 2000)
    d = f["n"] - f["s"]
    if seed == 0:  # the shortcut must give the study's own numbers
        b = cluster_bootstrap(c, y, st, cl, 50)
        assert np.allclose(d[:50], b["n"] - b["s"], atol=1e-12, rtol=0)
    out = [gap, d.std(ddof=1)]
    for k in (150, 2000):
        lo, hi = A.ci(d[:k])
        out.append(lo > 0 or hi < 0)
    return out


if __name__ == "__main__":
    rows = []
    with ProcessPoolExecutor(4) as ex:
        for name in NAMES:
            R = np.array(list(ex.map(one, [(name, i) for i in range(STUDIES)], chunksize=10)), float)
            rows.append(dict(scenario=name, studies=STUDIES, mean_gap=R[:, 0].mean(), true_sd=R[:, 0].std(ddof=1), bootstrap_sd=R[:, 1].mean(),
                             false_positive_150=R[:, 2].mean(), false_positive_2000=R[:, 3].mean()))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(A.ROOT / "analysis" / "v4d_checked" / "signal_interval_draws.csv", index=False)
