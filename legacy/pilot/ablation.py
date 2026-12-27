"""Genuine component ablation runner for DC-UABA (budget gating, submodularity, coverage, and UQ factors)."""

from __future__ import annotations

import argparse
import os

from run_experiment import run_benchmark
from analysis import run_all_analysis
from uncertainty_rag.config import ExperimentConfig

ABLATION_METHODS = [
    "DC-UABA",
    "DC-UABA-FixedBudget",
    "DC-UABA-MonotonicBudget",
    "DC-UABA-NoSubmodular",
    "DC-UABA-NoCoverage",
    "UABA-Orig",
    "TopK",
]


def main() -> None:
    p = argparse.ArgumentParser(description="DC-UABA Architectural Ablation Study")
    p.add_argument("--n-cal", type=int, default=40)
    p.add_argument("--n-test", type=int, default=60)
    p.add_argument("--budget", type=int, default=192)
    p.add_argument("--model", type=str, default="google/flan-t5-base")
    p.add_argument("--output-dir", type=str, default="results")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    cfg = ExperimentConfig(seed=args.seed, results_dir=args.output_dir)
    run_benchmark(
        cfg=cfg,
        model_name=args.model,
        n_cal=args.n_cal,
        n_test=args.n_test,
        budgets=[args.budget],
        methods=ABLATION_METHODS,
        output_dir=args.output_dir,
        run_corruption=True,
        seed=args.seed,
        tag="ablation",
    )
    run_all_analysis(os.path.join(args.output_dir, "dc_uaba_ablation.csv"), cfg.analysis_dir, tag="ablation")


if __name__ == "__main__":
    main()
