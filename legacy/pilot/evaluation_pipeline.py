"""Leakage-free evaluation pipeline for nested policy outputs (cluster-paired statistics + Holm-Bonferroni)."""

from __future__ import annotations

import argparse
import os

import pandas as pd

from run_nested_benchmark import _compute_paired_tests, _evaluate_depth_calibration, _summarize_policies


def evaluate_nested(
    tag: str,
    results_dir: str = "results",
    analysis_dir: str = "legacy/pilot/analysis",
    reference_policy: str = "NCD-Gate",
    seed: int = 42,
) -> None:
    os.makedirs(analysis_dir, exist_ok=True)
    pol_path = os.path.join(results_dir, f"policies_test_{tag}.csv")
    nest_path = os.path.join(results_dir, f"nested_raw_{tag}.csv")
    if not os.path.exists(pol_path):
        raise FileNotFoundError(f"Missing policy results: {pol_path}")

    policy_df = pd.read_csv(pol_path)
    summary = _summarize_policies(policy_df)
    summary.to_csv(os.path.join(analysis_dir, f"policy_summary_{tag}.csv"), index=False)

    paired = _compute_paired_tests(policy_df, ref=reference_policy)
    if len(paired):
        paired.to_csv(os.path.join(analysis_dir, f"paired_tests_{tag}.csv"), index=False)

    if os.path.exists(nest_path):
        nested_df = pd.read_csv(nest_path)
        cal_df = _evaluate_depth_calibration(nested_df, seed=seed)
        cal_df.to_csv(os.path.join(analysis_dir, f"calibration_ablation_{tag}.csv"), index=False)

    print(f"[Evaluation] Updated summaries for tag={tag} under {analysis_dir}/")


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate nested benchmark outputs with cluster-paired stats")
    p.add_argument("--tag", type=str, default="flan_t5_portion")
    p.add_argument("--results-dir", type=str, default="results")
    p.add_argument("--analysis-dir", type=str, default="legacy/pilot/analysis")
    p.add_argument("--reference", type=str, default="NCD-Gate")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    evaluate_nested(args.tag, args.results_dir, args.analysis_dir, args.reference, args.seed)


if __name__ == "__main__":
    main()
