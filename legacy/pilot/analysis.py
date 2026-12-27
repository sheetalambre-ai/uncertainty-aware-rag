"""Comprehensive statistical analysis for DC-UABA experiments.

Computes:
  - Per-method summary (F1, EM, ROUGE-L, MiniCheck, abstention, hallucination, tokens, efficiency, latency, true gold recall/MRR/NDCG/multi-hop)
  - Properly paired significance tests (Wilcoxon, permutation, paired bootstrap CI, Cohen's dz) with Holm-Bonferroni correction
  - Calibration & UQ feature-group ablations (RetrievalOnly, GenOnly, NLIOnly, pairwise, TriFactor; logreg, MLP, LightGBM)
  - Repeated-split Conformal Risk Control (CRC) & OOD leave-one-dataset-out CRC transfer
  - Finite-sample Selective Risk Control (SGR)
  - Retrieval-corruption robustness table (0%, 50%, 100%)
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List

import numpy as np
import pandas as pd

from uncertainty_rag.pilot.calibration import (
    FEATURE_GROUPS,
    evaluate_crc_single,
    evaluate_crc_splits,
    evaluate_uq_predictions,
    fit_and_predict_risk,
    selective_risk_control_threshold,
)
from uncertainty_rag.metrics import holm_bonferroni_adjust, paired_comparison


def summarize_methods(df: pd.DataFrame) -> pd.DataFrame:
    test = df[df["split"] == "test"].copy()
    agg_cols = {
        "f1": "mean",
        "em": "mean",
        "rouge_l": "mean",
        "minicheck_support": "mean",
        "abstained": "mean",
        "hallucinated": "mean",
        "attribution_precision": "mean",
        "gold_recall": "mean",
        "gold_mrr": "mean",
        "gold_ndcg": "mean",
        "multihop_frac_recall": "mean",
        "multihop_full_recall": "mean",
        "used_tokens": "mean",
        "target_budget": "mean",
        "f1_per_100tok": "mean",
        "retrieval_latency_ms": "mean",
        "selection_latency_ms": "mean",
        "gen_latency_ms": "mean",
        "nli_latency_ms": "mean",
        "total_latency_ms": "mean",
    }
    present = {k: v for k, v in agg_cols.items() if k in test.columns}
    summary = test.groupby("method", as_index=False).agg(present)
    # Answerable vs unanswerable F1 breakdown
    ans_f1 = test[test["is_answerable"] == 1].groupby("method")["f1"].mean().rename("f1_answerable")
    unans_f1 = test[test["is_answerable"] == 0].groupby("method")["f1"].mean().rename("f1_unanswerable")
    unans_hall = test[test["is_answerable"] == 0].groupby("method")["hallucinated"].mean().rename("halluc_unanswerable")
    summary = summary.merge(ans_f1, on="method", how="left")
    summary = summary.merge(unans_f1, on="method", how="left")
    summary = summary.merge(unans_hall, on="method", how="left")
    return summary.sort_values("f1", ascending=False).reset_index(drop=True)


def run_paired_tests(df: pd.DataFrame, reference_method: str = "DC-UABA") -> pd.DataFrame:
    """Pair per unique query ID (averaging across budgets if multiple) and Holm-correct."""
    test = df[df["split"] == "test"].copy()
    if reference_method not in test["method"].unique():
        return pd.DataFrame()
    metrics = [m for m in ("f1", "em", "used_tokens", "f1_per_100tok", "minicheck_support", "gold_recall", "hallucinated") if m in test.columns]
    # Average across budgets per (id, method) to avoid pseudo-replication!
    per_q = test.groupby(["id", "method"], as_index=False)[metrics].mean()
    ref = per_q[per_q["method"] == reference_method].set_index("id")

    rows: List[Dict] = []
    others = sorted(m for m in per_q["method"].unique() if m != reference_method)
    for metric in metrics:
        group_rows: List[Dict] = []
        p_wilcox_list: List[float] = []
        p_perm_list: List[float] = []
        for other in others:
            oth = per_q[per_q["method"] == other].set_index("id")
            common = ref.index.intersection(oth.index)
            if len(common) < 2:
                continue
            res = paired_comparison(ref.loc[common, metric], oth.loc[common, metric])
            res.update({"metric": metric, "method": reference_method, "baseline": other})
            group_rows.append(res)
            p_wilcox_list.append(res["p_wilcoxon"])
            p_perm_list.append(res["p_permutation"])
        adj_w = holm_bonferroni_adjust(p_wilcox_list)
        adj_p = holm_bonferroni_adjust(p_perm_list)
        for r, aw, ap in zip(group_rows, adj_w, adj_p):
            r["p_wilcoxon_holm"] = aw
            r["p_perm_holm"] = ap
            rows.append(r)
    return pd.DataFrame(rows)


def run_uq_ablation(df: pd.DataFrame, budget: int | None = None, seed: int = 42) -> pd.DataFrame:
    cal = df[df["split"] == "cal"].copy()
    test = df[df["split"] == "test"].copy()
    if budget is None and len(test):
        budget = int(test["base_budget"].mode().iloc[0])
    # Prefer DC-UABA rows; fall back to first available method
    target_method = "DC-UABA" if "DC-UABA" in cal["method"].unique() else cal["method"].unique()[0]
    cal_m = cal[cal["method"] == target_method]
    test_m = test[(test["method"] == target_method) & (test["base_budget"] == budget)]
    if len(cal_m) < 10 or len(test_m) < 10:
        return pd.DataFrame()

    rows = []
    for grp_name, cols in FEATURE_GROUPS.items():
        for model_type in ("logreg", "lightgbm", "mlp"):
            risks = fit_and_predict_risk(cal_m, test_m, cols, label_col="error", model_type=model_type, seed=seed)
            m = evaluate_uq_predictions(risks, test_m["error"].to_numpy())
            m.update({"method": target_method, "feature_group": grp_name, "model_type": model_type, "n_cal": len(cal_m), "n_test": len(test_m)})
            rows.append(m)
    return pd.DataFrame(rows)


def run_crc_and_ood(df: pd.DataFrame, budget: int | None = None, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    cal = df[df["split"] == "cal"].copy()
    test = df[df["split"] == "test"].copy()
    if budget is None and len(test):
        budget = int(test["base_budget"].mode().iloc[0])
    target_method = "DC-UABA" if "DC-UABA" in cal["method"].unique() else cal["method"].unique()[0]
    cal_m = cal[cal["method"] == target_method]
    test_m = test[(test["method"] == target_method) & (test["base_budget"] == budget)]
    if len(cal_m) < 10 or len(test_m) < 20:
        return pd.DataFrame(), pd.DataFrame()

    tf_risks = fit_and_predict_risk(cal_m, test_m, FEATURE_GROUPS["TriFactor"], label_col="error", model_type="logreg", seed=seed)
    losses = test_m["loss_f1"].to_numpy()
    crc_rows = evaluate_crc_splits(tf_risks, losses, alphas=(0.05, 0.10, 0.15, 0.20), n_splits=100, seed=seed)
    crc_df = pd.DataFrame(crc_rows)

    # SGR check at alpha_sel=0.10, 0.15, 0.20
    sgr_rows = []
    cal_risks = fit_and_predict_risk(cal_m, cal_m, FEATURE_GROUPS["TriFactor"], label_col="error", model_type="logreg", seed=seed)
    # Better: split test_m 50/50 for honest SGR check
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(test_m))
    mid = len(perm) // 2
    ci, ti = perm[:mid], perm[mid:]
    errs = test_m["error"].to_numpy()
    for a in (0.10, 0.15, 0.20):
        lam = selective_risk_control_threshold(tf_risks[ci], errs[ci], alpha_sel=a, delta=0.05)
        acc = tf_risks[ti] <= lam
        sgr_rows.append(
            {
                "alpha_sel": a,
                "coverage": float(np.mean(acc)) if len(acc) else 0.0,
                "empirical_cond_error": float(np.mean(errs[ti][acc])) if np.any(acc) else 0.0,
            }
        )
    sgr_df = pd.DataFrame(sgr_rows)

    # Leave-one-dataset-out OOD CRC transfer
    ood_rows = []
    combined = pd.concat([cal_m, test_m], ignore_index=True)
    datasets = sorted(combined["dataset"].unique())
    for ds in datasets:
        tr = combined[combined["dataset"] != ds]
        ev = combined[combined["dataset"] == ds]
        if len(tr) < 20 or len(ev) < 10:
            continue
        r_ev = fit_and_predict_risk(tr, ev, FEATURE_GROUPS["TriFactor"], label_col="error", model_type="logreg", seed=seed)
        r_tr = fit_and_predict_risk(tr, tr, FEATURE_GROUPS["TriFactor"], label_col="error", model_type="logreg", seed=seed)
        # Split half of source for CRC calibration to avoid in-sample optimism
        n_half = len(tr) // 2
        perm2 = np.random.default_rng(seed + 7).permutation(len(tr))
        cal_src = tr.iloc[perm2[:n_half]]
        fit_src = tr.iloc[perm2[n_half:]]
        r_cal_src = fit_and_predict_risk(fit_src, cal_src, FEATURE_GROUPS["TriFactor"], label_col="error", model_type="logreg", seed=seed)
        r_ev_honest = fit_and_predict_risk(fit_src, ev, FEATURE_GROUPS["TriFactor"], label_col="error", model_type="logreg", seed=seed)
        for alpha in (0.10, 0.20):
            crc_res = evaluate_crc_single(
                r_cal_src,
                cal_src["loss_f1"].to_numpy(),
                r_ev_honest,
                ev["loss_f1"].to_numpy(),
                alpha=alpha,
            )
            crc_res["held_out_dataset"] = ds
            crc_res["ood_auroc"] = evaluate_uq_predictions(r_ev_honest, ev["error"].to_numpy())["auroc"]
            ood_rows.append(crc_res)
    ood_df = pd.DataFrame(ood_rows)
    if len(sgr_df):
        crc_df.attrs["sgr"] = sgr_df
    return crc_df, ood_df


def run_all_analysis(results_csv: str, analysis_dir: str = "legacy/pilot/analysis", tag: str = "main") -> None:
    os.makedirs(analysis_dir, exist_ok=True)
    df = pd.read_csv(results_csv)
    print(f"[Analysis] Loaded {len(df)} rows from {results_csv}")

    summary = summarize_methods(df)
    summary.to_csv(os.path.join(analysis_dir, f"summary_{tag}.csv"), index=False)

    by_ds = (
        df[df["split"] == "test"]
        .groupby(["dataset", "method"], as_index=False)[["f1", "em", "used_tokens", "gold_recall", "minicheck_support", "hallucinated"]]
        .mean()
    )
    by_ds.to_csv(os.path.join(analysis_dir, f"by_dataset_{tag}.csv"), index=False)

    by_budget = (
        df[df["split"] == "test"]
        .groupby(["base_budget", "method"], as_index=False)[["f1", "em", "used_tokens", "target_budget", "f1_per_100tok", "gold_recall", "total_latency_ms"]]
        .mean()
    )
    by_budget.to_csv(os.path.join(analysis_dir, f"by_budget_{tag}.csv"), index=False)

    paired = run_paired_tests(df, reference_method="DC-UABA")
    if len(paired):
        paired.to_csv(os.path.join(analysis_dir, f"paired_tests_{tag}.csv"), index=False)

    uq_df = run_uq_ablation(df)
    if len(uq_df):
        uq_df.to_csv(os.path.join(analysis_dir, f"uq_ablation_{tag}.csv"), index=False)

    crc_df, ood_df = run_crc_and_ood(df)
    if len(crc_df):
        crc_df.to_csv(os.path.join(analysis_dir, f"crc_splits_{tag}.csv"), index=False)
        if "sgr" in crc_df.attrs:
            crc_df.attrs["sgr"].to_csv(os.path.join(analysis_dir, f"sgr_results_{tag}.csv"), index=False)
    if len(ood_df):
        ood_df.to_csv(os.path.join(analysis_dir, f"ood_crc_{tag}.csv"), index=False)

    # Corruption robustness table (if present)
    corr_df = df[df["split"].str.startswith("corrupt_") | (df["split"] == "test")].copy()
    if corr_df["drop_rate"].nunique() > 1:
        corr_budget = int(corr_df[corr_df["split"].str.startswith("corrupt_")]["base_budget"].mode().iloc[0])
        corr_sub = corr_df[corr_df["base_budget"] == corr_budget]
        corr_sum = (
            corr_sub.groupby(["drop_rate", "method"], as_index=False)[
                ["f1", "em", "used_tokens", "target_budget", "abstained", "hallucinated", "minicheck_support"]
            ]
            .mean()
        )
        corr_sum.to_csv(os.path.join(analysis_dir, f"corruption_robustness_{tag}.csv"), index=False)

    print(f"[Analysis] Saved summaries under {analysis_dir}/ (*_{tag}.csv)")
    print(summary[["method", "f1", "em", "used_tokens", "f1_per_100tok", "gold_recall", "minicheck_support", "hallucinated"]].round(4).to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=str, default="results/dc_uaba_main.csv")
    p.add_argument("--analysis-dir", type=str, default="legacy/pilot/analysis")
    p.add_argument("--tag", type=str, default="main")
    args = p.parse_args()
    run_all_analysis(args.results, args.analysis_dir, args.tag)


if __name__ == "__main__":
    main()
