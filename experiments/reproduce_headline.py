"""Recompute the headline results from data/v4_scores.csv and compare them with the published tables.

  python experiments/reproduce_headline.py            estimates and the intervals that need no refitting
  python experiments/reproduce_headline.py --refit    also the interval for H4 (regressions refitted in each of 2,000 draws)

Needs no GPU, no models and no dataset download. Exits with an error if a number does not match.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import v4_analyze as A
import v4d_stats as T
from uncertainty_rag.controls import cluster_bootstrap, stratified_auroc

NAMES = {"flan": "flan-t5-base", "qwen": "Qwen2.5-1.5B"}
CONTROLS = {"H1 nested - subset": "subset", "H2 nested - perm": "perm", "H3 nested - sample": "sample"}
EXACT, FITTED = 1e-6, 1e-4  # regressions may differ slightly between solver builds


def recorded_folds(d):
    """The study's folds. GroupKFold would split equal-sized clusters differently on another NumPy build."""
    return [(np.flatnonzero(d.fold != f), np.flatnonzero(d.fold == f)) for f in range(5)]


def scores() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "v4_scores.csv", float_precision="round_trip")
    return df[~df.abstain]


def transfer(old, new, cols):
    """Fit on the main study, minus clusters shared with the scored questions; score the unused questions (as in v4_confirm.py)."""
    def X(d):
        return np.column_stack([d[cols].to_numpy(float)] + [d.dataset == n for n in sorted(old.dataset.unique())])

    p = np.full(len(new), np.nan)
    for _, te in recorded_folds(new):
        tr = old[~old.cluster.isin(new.cluster.iloc[te])]
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        p[te] = m.fit(X(tr), tr.error).predict_proba(X(new.iloc[te]))[:, 1]
    return p


def check(args):
    tag, refit = args
    A.folds = recorded_folds  # used by A.crossfit; set here so that importing this file changes nothing
    df = scores()
    main, new = (df[(df.model == tag) & (df.split == s)].reset_index(drop=True) for s in ("main", "confirm"))
    y, st, cl = main.error.to_numpy(), main.dataset.to_numpy(), main.cluster.to_numpy()
    pub = pd.read_csv(ROOT / "analysis" / "v4_corrected" / "main_primary.csv").query("model == @tag").set_index("contrast")
    rows = []

    def row(name, est, ref, lo=np.nan, hi=np.nan, tol=EXACT):
        ok = abs(est - ref["diff"]) < tol and all(np.isnan(v) or abs(v - ref[k]) < tol for v, k in ((lo, "lo"), (hi, "hi")))
        rows.append(dict(model=NAMES[tag], result=name, n=int(ref["n"]), estimate=est, low=lo, high=hi, published=ref["diff"], match=ok))

    sc = {s: main[f"dis_{s}"].to_numpy() for s in A.SIGNALS}
    bt = cluster_bootstrap(sc, y, st, cl, 2000)
    auc = {k: stratified_auroc(v, y, st) for k, v in sc.items()}
    for name, other in CONTROLS.items():
        row(name, auc["nested"] - auc[other], pub.loc[name], *A.ci(bt["nested"] - bt[other]))

    base = A.single_depth(6)
    models = {"LR+nested": base + ["dis_nested"], "LR": base}
    fit = {k: stratified_auroc(A.crossfit(main, c, y), y, st) for k, c in models.items()}
    est, lo, hi = fit["LR+nested"] - fit["LR"], np.nan, np.nan
    if refit:
        b = T.refit_bootstrap(main, {}, models, y, 2000)
        lo, hi = T.normal_interval(est, b["LR+nested"] - b["LR"])
    row("H4 LR+nested - LR", est, pub.loc["H4 LR+nested - LR"], lo, hi, FITTED)

    # The deflationary result: on unused questions, all depths against the top-passage check alone.
    yn, sn = new.error.to_numpy(), new.dataset.to_numpy()
    a, b = (stratified_auroc(transfer(main, new, base + [c]), yn, sn) for c in ("dis_nested", "dis_top1"))
    ref = pd.read_csv(ROOT / "analysis" / "v4_corrected" / "confirm_tests.csv").query("model == @tag").set_index("contrast")
    row("C3 LR+nested - LR+a1", a - b, ref.loc["C3 LR+nested - LR+a1"], tol=FITTED)
    return rows


def agreement_table():
    """Error rate by whether the full answer matches the answer from the top passage alone."""
    df = scores()
    df["top_passage"] = np.where(df.dis_top1 == 0, "same answer", np.where(df.dis_top1 == 1, "no overlap", "partly the same"))
    t = df.groupby(["model", "split", "top_passage"]).error.agg(n="size", error_rate="mean").reset_index()
    return t.assign(model=t.model.map(NAMES))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refit", action="store_true")
    a = ap.parse_args()
    with ProcessPoolExecutor(2) as ex:
        t = pd.DataFrame([r for rows in ex.map(check, [("flan", a.refit), ("qwen", a.refit)]) for r in rows])
    print(t.round(4).to_string(index=False, na_rep="-"))
    print("\nError rate by agreement with the top-passage answer\n" + agreement_table().round(3).to_string(index=False))
    if not t.match.all():
        sys.exit("MISMATCH with the published tables")
    print(f"\nAll {len(t)} results match the published tables.")


if __name__ == "__main__":
    main()
