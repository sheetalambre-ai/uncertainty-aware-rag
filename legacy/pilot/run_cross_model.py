"""Cross-SLM generalization runner across verified Apache-2.0 models."""

from __future__ import annotations

import argparse
import os
import pandas as pd

from run_experiment import run_benchmark
from uncertainty_rag.pilot.calibration import FEATURE_GROUPS, evaluate_uq_predictions, fit_and_predict_risk
from uncertainty_rag.config import ExperimentConfig

VERIFIED_CROSS_MODELS = [
    ("Qwen/Qwen2.5-1.5B-Instruct", "qwen15b"),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "smollm2_17b"),
]


def main() -> None:
    p = argparse.ArgumentParser(description="Cross-model evaluation across Apache-2.0 SLMs")
    p.add_argument("--n-cal", type=int, default=15)
    p.add_argument("--n-test", type=int, default=20)
    p.add_argument("--budget", type=int, default=192)
    p.add_argument("--output-dir", type=str, default="results")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-minicheck", action="store_true")
    args = p.parse_args()

    cfg = ExperimentConfig(seed=args.seed, results_dir=args.output_dir)
    methods = ["TopK", "UABA-Orig", "DC-UABA"]
    summary_rows = []

    for model_name, short_tag in VERIFIED_CROSS_MODELS:
        print(f"\n=== Cross-Model Evaluation: {model_name} ===")
        df = run_benchmark(
            cfg=cfg,
            model_name=model_name,
            n_cal=args.n_cal,
            n_test=args.n_test,
            budgets=[args.budget],
            methods=methods,
            output_dir=args.output_dir,
            skip_minicheck=args.skip_minicheck,
            run_corruption=False,
            seed=args.seed,
            tag=f"cross_{short_tag}",
        )
        cal_u = df[(df["split"] == "cal") & (df["method"] == "DC-UABA")]
        test_u = df[(df["split"] == "test") & (df["method"] == "DC-UABA")]
        test_tk = df[(df["split"] == "test") & (df["method"] == "TopK")]
        test_orig = df[(df["split"] == "test") & (df["method"] == "UABA-Orig")]
        uq_ret = evaluate_uq_predictions(
            fit_and_predict_risk(cal_u, test_u, FEATURE_GROUPS["RetrievalOnly"], seed=args.seed),
            test_u["error"].to_numpy(),
        )
        uq_tf = evaluate_uq_predictions(
            fit_and_predict_risk(cal_u, test_u, FEATURE_GROUPS["TriFactor"], seed=args.seed),
            test_u["error"].to_numpy(),
        )
        summary_rows.append(
            {
                "model": model_name,
                "n_test": len(test_u),
                "topk_f1": float(test_tk["f1"].mean()),
                "topk_tokens": float(test_tk["used_tokens"].mean()),
                "uaba_orig_f1": float(test_orig["f1"].mean()),
                "uaba_orig_tokens": float(test_orig["used_tokens"].mean()),
                "dc_uaba_f1": float(test_u["f1"].mean()),
                "dc_uaba_tokens": float(test_u["used_tokens"].mean()),
                "dc_uaba_minicheck": float(test_u["minicheck_support"].mean()),
                "ret_auroc": uq_ret["auroc"],
                "trifactor_auroc": uq_tf["auroc"],
                "ret_ece": uq_ret["ece"],
                "trifactor_ece": uq_tf["ece"],
                "ret_aurc": uq_ret["aurc"],
                "trifactor_aurc": uq_tf["aurc"],
            }
        )

    out_path = os.path.join(cfg.analysis_dir, "cross_model_summary.csv")
    pd.DataFrame(summary_rows).to_csv(out_path, index=False)
    print(f"\n[Cross-Model] Saved {out_path}")
    print(pd.DataFrame(summary_rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
