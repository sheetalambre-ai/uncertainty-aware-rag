"""Leakage-free dev-only cost-penalty tuning for NCD-Gate over precomputed nested outputs."""

from __future__ import annotations

import argparse
import os

import pandas as pd

from uncertainty_rag.pilot.policies import run_all_policies


def tune_on_dev(
    tag: str,
    depths: list[int],
    results_dir: str = "results",
    analysis_dir: str = "legacy/pilot/analysis",
    seed: int = 42,
) -> pd.DataFrame:
    nested_df = pd.read_csv(os.path.join(results_dir, f"nested_raw_{tag}.csv"))
    topk_df = pd.read_csv(os.path.join(results_dir, f"single_topk_{tag}.csv"))
    uaba_df = pd.read_csv(os.path.join(results_dir, f"single_uaba_{tag}.csv"))

    rows = []
    # Sweep strictly on dev -> evaluate once on held-out summary for cost-quality frontier
    for cp in (0.005, 0.015, 0.025, 0.05, 0.10):
        pol_df, tuned = run_all_policies(nested_df, topk_df, uaba_df, depths=depths, cost_penalty=cp, seed=seed)
        g = pol_df[pol_df["policy"] == "NCD-Gate"]
        rows.append(
            {
                "cost_penalty": cp,
                "tau_stop_dev": tuned["policies"]["NCD-Gate"]["tau_stop"],
                "f1": float(g["f1"].mean()),
                "em": float(g["em"].mean()),
                "slm_calls": float(g["slm_calls"].mean()),
                "nli_calls": float(g["nli_calls"].mean()),
                "input_tokens_total": float(g["input_tokens_total"].mean()),
                "generated_tokens_total": float(g["generated_tokens_total"].mean()),
                "hallucinated": float(g["hallucinated"].mean()),
            }
        )
    out = pd.DataFrame(rows)
    os.makedirs(analysis_dir, exist_ok=True)
    out_path = os.path.join(analysis_dir, f"cost_penalty_sweep_{tag}.csv")
    out.to_csv(out_path, index=False)
    print(f"[Tuning] Saved {out_path}")
    print(out.round(4).to_string(index=False))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Dev-only cost-penalty sweep for NCD-Gate")
    p.add_argument("--tag", type=str, default="flan_t5_portion")
    p.add_argument("--depths", type=int, nargs="+", default=[1, 2, 4, 6])
    p.add_argument("--results-dir", type=str, default="results")
    p.add_argument("--analysis-dir", type=str, default="legacy/pilot/analysis")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    tune_on_dev(args.tag, args.depths, args.results_dir, args.analysis_dir, args.seed)


if __name__ == "__main__":
    main()
