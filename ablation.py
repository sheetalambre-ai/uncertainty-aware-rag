# ==========================================================
# UABA ABLATION STUDY
# ==========================================================
#
# IEEE-targeted ablation of four architectural components:
#   A1 — No adaptive budget (static base_budget)
#   A2 — No utility optimization (naive top-K)
#   A3 — Deterministic retrieval (no stochastic sampling)
#   A4 — Margin sweep (suppression threshold sensitivity)
#   A5 — HYBRID_ALPHA sweep (dense weight sensitivity)
#
# Plugs into run_experiment.py execution flow.
# Outputs feed directly into evaluation_pipeline.py and
# analysis.pareto_frontier().
#
# ==========================================================

import os
import gc
import json
import time
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from tqdm import tqdm

# Workaround for pyarrow crash in sentence_transformers
try:
    import pyarrow
    import datasets
except ImportError:
    pass

import config
import retriever
import data_pipeline
from run_experiment import run_example, set_all_seeds

# Helper functions for runtime patching
def set_retriever_deterministic(val):
    retriever.DETERMINISTIC_RETRIEVAL = val

def set_suppression_factor(val):
    retriever.SUPPRESSION_FACTOR = val

def set_hybrid_alpha(val):
    retriever.HYBRID_ALPHA = val

def reset_retriever_defaults():
    retriever.DETERMINISTIC_RETRIEVAL = False
    retriever.SUPPRESSION_FACTOR = 1.0
    retriever.HYBRID_ALPHA = getattr(config, "HYBRID_ALPHA", 0.70)

def cohens_d(x, y):
    x = np.array(x)
    y = np.array(y)
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return 0.0
    pooled = np.sqrt(((nx - 1) * np.var(x) + (ny - 1) * np.var(y)) / (nx + ny - 2))
    if pooled <= 1e-12:
        return 0.0
    return (np.mean(x) - np.mean(y)) / pooled

def select_subset(data_test, max_per_dataset=3):
    datasets_seen = {}
    subset = []
    for row in data_test:
        ds = row["dataset"]
        datasets_seen[ds] = datasets_seen.get(ds, 0)
        if datasets_seen[ds] < max_per_dataset:
            subset.append(row)
            datasets_seen[ds] += 1
    return subset

def run_ablation():
    print("========== Starting UABA Ablation Study ==========")
    
    # Ensure folders exist
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    os.makedirs(config.ANALYSIS_DIR, exist_ok=True)
    
    # Load all data
    data = data_pipeline.load_all()
    test_rows = data.get("test", [])
    
    # Select subset for ablation study (10 queries across active datasets)
    subset = select_subset(test_rows, max_per_dataset=2)
    print(f"Selected representative subset of {len(subset)} queries for ablation study:")
    counts = {}
    for r in subset:
        counts[r["dataset"]] = counts.get(r["dataset"], 0) + 1
    for ds, count in counts.items():
        print(f"  {ds}: {count}")
        
    # Define configurations
    configs = [
        {
            "name": "Full UABA",
            "method": "UABA",
            "setup": lambda: reset_retriever_defaults(),
            "desc": "Baseline Full UABA Model"
        },
        {
            "name": "A1: No Adaptive Budget",
            "method": "UABA-FixedBudget",
            "setup": lambda: reset_retriever_defaults(),
            "desc": "Static base_budget allocation (alpha=0)"
        },
        {
            "name": "A2: No Utility (Naive Top-K)",
            "method": "UABA-NaiveTopK",
            "setup": lambda: reset_retriever_defaults(),
            "desc": "Ranked selection up to adaptive budget"
        },
        {
            "name": "A3: Deterministic Retrieval",
            "method": "UABA",
            "setup": lambda: set_retriever_deterministic(True),
            "desc": "Bypasses temperature-based stochastic oversampling"
        },
        {
            "name": "A4: Margin Sweep (k=0.0)",
            "method": "UABA",
            "setup": lambda: set_suppression_factor(0.0),
            "desc": "Suppression threshold = score_mean"
        },
        {
            "name": "A4: Margin Sweep (k=0.5)",
            "method": "UABA",
            "setup": lambda: set_suppression_factor(0.5),
            "desc": "Suppression threshold = score_mean - 0.5 * score_std"
        },
        {
            "name": "A4: Margin Sweep (k=1.5)",
            "method": "UABA",
            "setup": lambda: set_suppression_factor(1.5),
            "desc": "Suppression threshold = score_mean - 1.5 * score_std"
        },
        {
            "name": "A4: Margin Sweep (k=2.0)",
            "method": "UABA",
            "setup": lambda: set_suppression_factor(2.0),
            "desc": "Suppression threshold = score_mean - 2.0 * score_std"
        },
        {
            "name": "A5: Hybrid Alpha Sweep (alpha=0.0)",
            "method": "UABA",
            "setup": lambda: set_hybrid_alpha(0.0),
            "desc": "Pure BM25 sparse retrieval"
        },
        {
            "name": "A5: Hybrid Alpha Sweep (alpha=0.3)",
            "method": "UABA",
            "setup": lambda: set_hybrid_alpha(0.3),
            "desc": "Sparse-dominant hybrid retrieval"
        },
        {
            "name": "A5: Hybrid Alpha Sweep (alpha=0.5)",
            "method": "UABA",
            "setup": lambda: set_hybrid_alpha(0.5),
            "desc": "Equal weight hybrid retrieval"
        },
        {
            "name": "A5: Hybrid Alpha Sweep (alpha=1.0)",
            "method": "UABA",
            "setup": lambda: set_hybrid_alpha(1.0),
            "desc": "Pure dense embedding retrieval"
        }
    ]
    
    budgets = [256]
    seeds = [42]
    
    all_records = []
    
    total_steps = len(configs) * len(subset) * len(budgets) * len(seeds)
    progress_bar = tqdm(total=total_steps, desc="Running Ablation Study")
    
    for run_cfg in configs:
        cfg_name = run_cfg["name"]
        method_name = run_cfg["method"]
        setup_fn = run_cfg["setup"]
        
        print(f"\nEvaluating Config: {cfg_name}...")
        
        for seed in seeds:
            set_all_seeds(seed)
            setup_fn()
            
            for budget in budgets:
                for idx, row in enumerate(subset):
                    try:
                        example_seed = seed * 10000 + idx
                        set_all_seeds(example_seed)
                        
                        row_with_seed = dict(row)
                        row_with_seed["_run_seed"] = seed * 100 + idx
                        
                        # Call run_example from run_experiment.py
                        rec = run_example(
                            row=row_with_seed,
                            base_budget=budget,
                            method_name=method_name,
                            abstention_threshold=1.1
                        )
                        
                        # Add tracking fields
                        rec["ablation_config"] = cfg_name
                        rec["seed"] = seed
                        all_records.append(rec)
                        
                    except Exception as e:
                        print(f"Error on {cfg_name} | budget {budget} | query {idx}: {e}")
                        
                    progress_bar.update(1)
                    gc.collect()
                    
    progress_bar.close()
    reset_retriever_defaults()
    
    # Save raw records to CSV
    df = pd.DataFrame(all_records)
    raw_results_path = os.path.join(config.RESULTS_DIR, "uaba_ablation_results.csv")
    df.to_csv(raw_results_path, index=False)
    print(f"Saved raw ablation results to {raw_results_path}")
    
    # Perform Analysis
    analyze_ablation_results(df)

def analyze_ablation_results(df):
    print("\n========== Analyzing Ablation Results ==========")
    
    # Group results by ablation config
    grouped = df.groupby("ablation_config")
    
    # Baseline dataframe to compute paired statistical tests
    baseline_df = df[df["ablation_config"] == "Full UABA"]
    
    summary_rows = []
    
    for name, g in grouped:
        # Check alignment for paired tests
        merged = pd.merge(
            baseline_df,
            g,
            on=["id", "dataset", "base_budget", "seed"],
            suffixes=('_baseline', '_ablation')
        )
        
        mean_f1 = g["f1"].mean()
        mean_tokens = g["used_tokens"].mean()
        mean_cue = g["cue"].mean() if "cue" in g.columns else g["f1"].mean()
        mean_coverage = g["coverage"].mean() if "coverage" in g.columns else 0.0
        
        # Budget Efficiency = F1 / max(tokens, 1)
        mean_efficiency = (g["f1"] / np.maximum(g["used_tokens"], 1)).mean()
        
        # Paired t-tests
        if len(merged) >= 2:
            try:
                t_stat, p_val = ttest_rel(merged["f1_baseline"], merged["f1_ablation"])
                d_val = cohens_d(merged["f1_baseline"], merged["f1_ablation"])
            except Exception:
                t_stat, p_val, d_val = 0.0, 1.0, 0.0
        else:
            t_stat, p_val, d_val = 0.0, 1.0, 0.0
            
        summary_rows.append({
            "Ablation Config": name,
            "F1 Mean": mean_f1,
            "Used Tokens Mean": mean_tokens,
            "Utility (CUE) Mean": mean_cue,
            "Coverage Mean": mean_coverage,
            "Token Efficiency Mean": mean_efficiency,
            "Paired t-stat (F1 vs Full)": t_stat,
            "p-value": p_val,
            "Cohen's d": d_val
        })
        
    summary_df = pd.DataFrame(summary_rows)
    
    # Ensure Full UABA is at the top of the summary for presentation
    baseline_mask = summary_df["Ablation Config"] == "Full UABA"
    summary_df = pd.concat([summary_df[baseline_mask], summary_df[~baseline_mask]], ignore_index=True)
    
    # Save summary report
    summary_path = os.path.join(config.ANALYSIS_DIR, "ablation_analysis.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved ablation summary report to {summary_path}")
    
    # Display Formatted Summary
    print("\n" + "="*80)
    print("                      UABA ABLATION STUDY RESULTS")
    print("="*80)
    print(summary_df[["Ablation Config", "F1 Mean", "Used Tokens Mean", "Token Efficiency Mean", "p-value", "Cohen's d"]].round(4).to_string(index=False))
    print("="*80)

if __name__ == "__main__":
    run_ablation()
