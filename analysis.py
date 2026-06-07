# ==========================================================
# UABA ANALYSIS PIPELINE
# ==========================================================
#
# Features:
# - Entropy-bin analysis
# - Adaptive budget analysis
# - Runtime-performance analysis
# - Pareto frontier analysis
# - Statistical robustness analysis
# - Cross-dataset generalization
# - Bootstrap confidence intervals
# - Publication-ready outputs
#
# ==========================================================

import os
import ast
import json

import numpy as np
import pandas as pd

from scipy.stats import (
    pearsonr,
    spearmanr
)

# ==========================================================
# CONFIG
# ==========================================================

RESULT_PATH = os.path.join(
    "results",
    "uaba_results.csv"
)

ANALYSIS_DIR = "analysis"

os.makedirs(
    ANALYSIS_DIR,
    exist_ok=True
)

# ==========================================================
# BOOTSTRAP CI
# ==========================================================

def bootstrap_ci(
    values,
    n_boot=1000,
    ci=95
):

    values = np.array(values)

    if len(values) == 0:

        return {
            "mean": 0.0,
            "lower": 0.0,
            "upper": 0.0
        }

    means = []

    rng = np.random.default_rng(42)

    for _ in range(n_boot):

        sample = rng.choice(
            values,
            size=len(values),
            replace=True
        )

        means.append(
            np.mean(sample)
        )

    lower = np.percentile(
        means,
        (100-ci)/2
    )

    upper = np.percentile(
        means,
        100-(100-ci)/2
    )

    return {
        "mean": float(np.mean(values)),
        "lower": float(lower),
        "upper": float(upper)
    }

# ==========================================================
# COHEN'S D
# ==========================================================

def cohens_d(x, y):

    x = np.array(x)
    y = np.array(y)

    nx = len(x)
    ny = len(y)

    if nx < 2 or ny < 2:
        return 0.0

    dof = nx + ny - 2

    pooled = np.sqrt(
        (
            ((nx - 1) * np.var(x))
            +
            ((ny - 1) * np.var(y))
        ) / max(dof, 1)
    )

    if pooled <= 1e-12:
        return 0.0

    return float(
        (np.mean(x) - np.mean(y))
        /
        pooled
    )


# ==========================================================
# PARETO FRONTIER
# ==========================================================

def pareto_frontier(records):

    frontier = []

    for i, r1 in enumerate(records):

        dominated = False

        for j, r2 in enumerate(records):

            if i == j:
                continue

            better_or_equal = (
                r2["f1"] >= r1["f1"]
                and
                r2["cue"] >= r1["cue"]
                and
                r2["used_tokens"] <= r1["used_tokens"]
            )

            strictly_better = (
                r2["f1"] > r1["f1"]
                or
                r2["cue"] > r1["cue"]
                or
                r2["used_tokens"] < r1["used_tokens"]
            )

            if better_or_equal and strictly_better:

                dominated = True
                break

        if not dominated:
            frontier.append(r1)

    return frontier

# ==========================================================
# LOAD
# ==========================================================

def load_results():

    df = pd.read_csv(
        RESULT_PATH
    )

    return df

# ==========================================================
# SAVE
# ==========================================================

def save_csv(
    df,
    name
):

    path = os.path.join(
        ANALYSIS_DIR,
        name
    )

    df.to_csv(
        path,
        index=False
    )

    print(
        f"\nSaved:\n{path}"
    )

# ==========================================================
# ENTROPY BINS
# ==========================================================

def add_entropy_bins(df):

    bins = [
        0.0,
        0.33,
        0.66,
        1.0
    ]

    labels = [
        "low",
        "medium",
        "high"
    ]

    entropy_col = "entropy"

    df["entropy_bin"] = pd.cut(

        df[entropy_col],

        bins=bins,

        labels=labels,

        include_lowest=True
    )

    return df

# ==========================================================
# BUDGET EXPANSION RATIO
# ==========================================================

def compute_ber(df):

    if "adaptive_budget" not in df.columns:

        df["adaptive_budget"] = (
            df["used_tokens"]
        )

    df["ber"] = (

        df["adaptive_budget"]

        /

        np.maximum(
            df["base_budget"],
            1
        )
    )

    return df

# ==========================================================
# ADAPTIVE ALLOCATION GAIN
# ==========================================================

def adaptive_allocation_gain(df):

    print(
        "\n========== "
        "ADAPTIVE ALLOCATION GAIN "
        "==========\n"
    )

    rows = []

    budgets = sorted(
        df["base_budget"].unique()
    )

    for budget in budgets:

        subset = df[
            df["base_budget"] == budget
        ]

        uaba = subset[
            subset["method"] == "UABA"
        ]["f1"].values

        baselines = subset[
            subset["method"] != "UABA"
        ]

        grouped = baselines.groupby(
            "method"
        )

        for method, g in grouped:

            base_f1 = g["f1"].values

            n = min(
                len(uaba),
                len(base_f1)
            )

            gain = np.mean(
                uaba[:n]
            ) - np.mean(
                base_f1[:n]
            )

            effect = cohens_d(
                uaba[:n],
                base_f1[:n]
            )

            rows.append({

                "budget":
                    budget,

                "baseline":
                    method,

                "aag":
                    gain,

                "cohens_d":
                    effect
            })

    out = pd.DataFrame(rows)

    print(out)

    save_csv(
        out,
        "adaptive_allocation_gain.csv"
    )

    return out

# ==========================================================
# ENTROPY-BIN ANALYSIS
# ==========================================================

def entropy_bin_analysis(df):

    print(
        "\n========== "
        "ENTROPY BIN ANALYSIS "
        "==========\n"
    )

    rows = []

    grouped = df.groupby(
        ["entropy_bin", "method"]
    )

    for (bin_name, method), g in grouped:

        f1_ci = bootstrap_ci(
            g["f1"]
        )

        rows.append({

            "entropy_bin":
                bin_name,

            "method":
                method,

            "f1_mean":
                f1_ci["mean"],

            "f1_ci_lower":
                f1_ci["lower"],

            "f1_ci_upper":
                f1_ci["upper"],

            "coverage_mean":
                np.mean(g["coverage"]),

            "ruae_mean":
                np.mean(g["ruae"]),

            "cue_mean":
                np.mean(g["cue"]),

            "used_tokens_mean":
                np.mean(g["used_tokens"]),

            "count":
                len(g)
        })

    out = pd.DataFrame(rows)

    print(out)

    save_csv(
        out,
        "entropy_bin_analysis.csv"
    )

    return out

# ==========================================================
# ENTROPY-BUDGET CORRELATION
# ==========================================================

def entropy_budget_correlation(df):

    print(
        "\n========== "
        "ENTROPY-BUDGET CORRELATION "
        "==========\n"
    )

    uaba = df[
        df["method"] == "UABA"
    ]

    entropy = uaba[
        "entropy"
    ]

    budget = uaba[
        "adaptive_budget"
    ]

    if np.std(entropy) < 1e-12 or np.std(budget) < 1e-12:
        pear = 0.0
        spear = 0.0
    else:
        pear = pearsonr(
            entropy,
            budget
        )[0]

        spear = spearmanr(
            entropy,
            budget
        )[0]

    out = pd.DataFrame([{

        "pearson":
            pear,

        "spearman":
            spear
    }])

    print(out)

    save_csv(
        out,
        "entropy_budget_correlation.csv"
    )

    return out


# ==========================================================
# PARETO ANALYSIS
# ==========================================================

def pareto_analysis(df):

    print(
        "\n========== "
        "PARETO ANALYSIS "
        "==========\n"
    )

    records = []

    grouped = df.groupby(
        "method"
    ).mean(numeric_only=True)

    for method in grouped.index:

        records.append({

            "method":
                method,

            "f1":
                grouped.loc[
                    method,
                    "f1"
                ],

            "cue":
                grouped.loc[
                    method,
                    "cue"
                ],

            "used_tokens":
                grouped.loc[
                    method,
                    "used_tokens"
                ]
        })

    frontier = pareto_frontier(
        records
    )

    out = pd.DataFrame(frontier)

    print(out)

    save_csv(
        out,
        "pareto_frontier.csv"
    )

    return out

# ==========================================================
# DATASET GENERALIZATION
# ==========================================================

def dataset_generalization(df):

    if "dataset" not in df.columns:
        return None

    print(
        "\n========== "
        "DATASET GENERALIZATION "
        "==========\n"
    )

    grouped = df.groupby(
        ["dataset", "method"]
    ).mean(numeric_only=True)

    out = grouped.reset_index()

    print(out)

    save_csv(
        out,
        "dataset_generalization.csv"
    )

    return out

# ==========================================================
# UNKNOWN ANSWER ANALYSIS
# ==========================================================

def unknown_answer_analysis(df):

    if "prediction" not in df.columns:
        return None

    print(
        "\n========== "
        "UNKNOWN ANSWER ANALYSIS "
        "==========\n"
    )
    df["prediction"] = (
        df["prediction"]
        .fillna("")
        .astype(str)
    )

    df["is_unknown"] = df["prediction"].str.lower() == "unknown"
    df["false_unknown"] = df["is_unknown"] & (df["coverage"] > 0)
    
    overall = df.groupby("method")[["is_unknown", "false_unknown"]].mean(numeric_only=True)
    print("Overall Unknown Frequency:\n", overall)
    
    if "dataset" in df.columns:
        ds_grouped = df.groupby(["dataset", "method"])[["is_unknown"]].mean(numeric_only=True)
        print("\nUnknown Frequency by Dataset:\n", ds_grouped)
        
    if "entropy_bin" in df.columns:
        ent_grouped = df.groupby(["entropy_bin", "method"])[["is_unknown"]].mean(numeric_only=True)
        print("\nUnknown Frequency by Entropy Bin:\n", ent_grouped)
        
    save_csv(
        overall.reset_index(),
        "unknown_answer_analysis.csv"
    )

    return overall

# ==========================================================
# STATISTICAL SIGNIFICANCE
# ==========================================================

def statistical_significance(df):

    print(
        "\n========== "
        "STATISTICAL SIGNIFICANCE "
        "==========\n"
    )

    from scipy.stats import ttest_rel, wilcoxon

    uaba = df[df["method"] == "UABA"]

    if len(uaba) == 0:
        return None

    rows = []

    baselines = df[df["method"] != "UABA"]

    for method, g in baselines.groupby("method"):

        merged = pd.merge(
            uaba,
            g,
            on=["id", "dataset", "base_budget"],
            suffixes=('_uaba', '_base')
        )

        if len(merged) < 2:
            continue

        metrics_list = ["f1", "em", "cue", "budget_efficiency"]
        metric_names = {"f1": "F1", "em": "EM", "cue": "utility", "budget_efficiency": "token efficiency"}
        for met in metrics_list:
            if met + "_uaba" not in merged.columns or met + "_base" not in merged.columns:
                continue
            
            m_uaba = merged[met + "_uaba"].values
            m_base = merged[met + "_base"].values
            
            try:
                t_stat, p_ttest = ttest_rel(m_uaba, m_base)
                w_stat, p_wilcoxon = wilcoxon(m_uaba, m_base)
            except:
                p_ttest, p_wilcoxon = 1.0, 1.0
                
            effect = cohens_d(m_uaba, m_base)
            diffs = m_uaba - m_base
            ci = bootstrap_ci(diffs)
            
            rows.append({
                "metric": metric_names[met],
                "baseline": method,
                "method": "UABA",
                "mean_difference": ci["mean"],
                "p_ttest": p_ttest,
                "p_wilcoxon": p_wilcoxon,
                "ci_lower": ci["lower"],
                "ci_upper": ci["upper"],
                "effect_size": effect
            })
        
    out = pd.DataFrame(rows)

    print(out)

    save_csv(
        out,
        "statistical_tests.csv"
    )

    return out

# ==========================================================
# SEED ROBUSTNESS
# ==========================================================

def seed_robustness_analysis(df):
    if "seed" not in df.columns and "_run_seed" not in df.columns:
        return None
        
    seed_col = "seed" if "seed" in df.columns else "_run_seed"
    
    print("\n========== SEED ROBUSTNESS ==========\n")
    rows = []
    for method, g in df.groupby("method"):
        for metric in ["f1", "em", "cue", "budget_efficiency"]:
            if metric not in g.columns:
                continue
            
            seeds_vals = g.groupby(seed_col)[metric].mean()
            
            mean_val = np.mean(seeds_vals)
            std_val = np.std(seeds_vals)
            ci = bootstrap_ci(seeds_vals)
            
            rows.append({
                "method": method,
                "metric": metric,
                "mean": mean_val,
                "std": std_val,
                "95CI_lower": ci["lower"],
                "95CI_upper": ci["upper"]
            })
            
    out = pd.DataFrame(rows)
    save_csv(out, "seed_robustness.csv")
    return out

# ==========================================================
# RETRIEVAL DIAGNOSTICS & ENTROPY VALIDATION
# ==========================================================

def retrieval_and_entropy_validation(df):
    print("\n========== RETRIEVAL & ENTROPY VALIDATION ==========\n")
    
    # Retrieval Metrics
    ret_rows = []
    for method, g in df.groupby("method"):
        rec = g["recall"].mean() if "recall" in g.columns else 0.0
        mrr = g["mrr"].mean() if "mrr" in g.columns else 0.0
        ndcg = g["ndcg"].mean() if "ndcg" in g.columns else 0.0
        
        ret_rows.append({
            "method": method,
            "Recall@k": rec,
            "MRR": mrr,
            "NDCG": ndcg
        })
    ret_out = pd.DataFrame(ret_rows)
    save_csv(ret_out, "retrieval_metrics.csv")
    
    # Entropy Validation
    uaba = df[df["method"] == "UABA"]
    if len(uaba) == 0:
        return
        
    entropy = uaba["entropy"].values
    
    metrics_to_correlate = {
        "budget": "adaptive_budget",
        "F1": "f1",
        "utility": "cue",
        "coverage": "coverage",
        "token_usage": "used_tokens",
        "recall": "recall"
    }
    
    corr_rows = []
    for name, col in metrics_to_correlate.items():
        if col not in uaba.columns:
            continue
        
        vals = uaba[col].values
        if np.std(entropy) < 1e-12 or np.std(vals) < 1e-12:
            p, s = 0.0, 0.0
        else:
            p = pearsonr(entropy, vals)[0]
            s = spearmanr(entropy, vals)[0]
            
        corr_rows.append({
            "metric": name,
            "Pearson": p,
            "Spearman": s
        })
        
    ent_out = pd.DataFrame(corr_rows)
    save_csv(ent_out, "entropy_validation.csv")

# ==========================================================
# ENTROPY CALIBRATION METRICS
# ==========================================================

from sklearn.metrics import roc_auc_score, average_precision_score

def entropy_calibration_metrics(df):
    print("\n========== ENTROPY CALIBRATION METRICS ==========\n")
    uaba = df[df["method"] == "UABA"]
    if len(uaba) == 0:
        return None
        
    entropy = uaba["entropy"].values
    
    correctness = (uaba["f1"] >= 0.5).astype(float).values
        
    error = 1.0 - correctness
    retrieval_certainty = np.clip(1.0 - entropy, 0.0, 1.0)
    
    brier = np.mean((retrieval_certainty - correctness) ** 2)
    
    try:
        auroc = roc_auc_score(error, entropy)
        auprc = average_precision_score(error, entropy)
    except:
        auroc, auprc = np.nan, np.nan
        
    mean_h_error = np.mean(entropy[error == 1]) if np.sum(error) > 0 else 0.0
    mean_h_correct = np.mean(entropy[correctness == 1]) if np.sum(correctness) > 0 else 0.0
    h_gap = mean_h_error - mean_h_correct
    
    bins = np.linspace(0, 1.0, 11)
    ece = 0.0
    total = len(retrieval_certainty)
    
    curve_rows = []
    
    for i in range(len(bins)-1):
        low, high = bins[i], bins[i+1]
        if i == len(bins) - 2:
            mask = (retrieval_certainty >= low) & (retrieval_certainty <= high)
        else:
            mask = (retrieval_certainty >= low) & (retrieval_certainty < high)
            
        n_bin = np.sum(mask)
        if n_bin > 0:
            mean_certainty = np.mean(retrieval_certainty[mask])
            mean_acc = np.mean(correctness[mask])
            ece += (n_bin / total) * np.abs(mean_certainty - mean_acc)
            
            curve_rows.append({
                "bin_low": low,
                "bin_high": high,
                "mean_retrieval_certainty": mean_certainty,
                "mean_accuracy": mean_acc,
                "count": n_bin
            })
            
    out_curve = pd.DataFrame(curve_rows)
    save_csv(out_curve, "confidence_accuracy_curve.csv")
    
    try:
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(6, 5))
        plt.plot(out_curve["mean_retrieval_certainty"], out_curve["mean_accuracy"], marker='o', label="Calibration")
        plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label="Perfect")
        plt.xlabel("Mean Retrieval Certainty")
        plt.ylabel("Empirical Accuracy (EM/F1)")
        plt.title(f"Reliability Diagram (ECE: {ece:.4f})")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(ANALYSIS_DIR, "reliability_diagram.png"), dpi=300)
        plt.close()
        
        plt.figure(figsize=(6, 5))
        correct_ent = entropy[correctness == 1]
        incorrect_ent = entropy[correctness == 0]
        plt.boxplot([correct_ent, incorrect_ent], tick_labels=["Correct", "Incorrect"])
        plt.ylabel("Retrieval Entropy")
        plt.title(f"Uncertainty Discrimination (AUROC: {auroc:.4f})")
        plt.savefig(os.path.join(ANALYSIS_DIR, "entropy_vs_error.png"), dpi=300)
        plt.close()
    except Exception as e:
        print(f"Skipping reliability plots: {e}")
    
    metrics = pd.DataFrame([{
        "ECE": ece,
        "Brier_Score": brier,
        "AUROC": auroc,
        "AUPRC": auprc,
        "Entropy_Discrimination_Gap": h_gap
    }])
    save_csv(metrics, "entropy_calibration_metrics.csv")
    
    print(metrics)
    return metrics

# ==========================================================
# FAILURE ANALYSIS
# ==========================================================

def failure_analysis(df):
    print("\n========== FAILURE ANALYSIS ==========\n")
    uaba = df[df["method"] == "UABA"].copy()
    if len(uaba) == 0:
        return
        
    if "query" in uaba.columns and "prediction" in uaba.columns and "answer" in uaba.columns:
        uaba = uaba.drop_duplicates(subset=["query", "prediction", "answer"])
        
    ent_med = uaba["entropy"].median()
    
    high_ent = uaba["entropy"] >= ent_med
    low_ent = uaba["entropy"] < ent_med
    
    success = uaba["f1"] >= 0.5
    failure = uaba["f1"] < 0.5
    
    over_alloc = (uaba["used_tokens"] > uaba["base_budget"]) & failure
    under_alloc = (uaba["used_tokens"] < uaba["base_budget"]) & failure
    
    buckets = {
        "high_entropy_success": uaba[high_ent & success],
        "high_entropy_failure": uaba[high_ent & failure],
        "low_entropy_success": uaba[low_ent & success],
        "low_entropy_failure": uaba[low_ent & failure],
        "budget_over_allocation": uaba[over_alloc],
        "budget_under_allocation": uaba[under_alloc]
    }
    
    examples = {}
    for name, subset in buckets.items():
        if len(subset) == 0:
            continue
        
        sample = subset.sample(min(5, len(subset)), random_state=42)
        ex_list = []
        for _, row in sample.iterrows():
            ex = {
                "query": row.get("query", ""),
                "entropy": float(row.get("entropy", 0.0)),
                "budget": int(row.get("adaptive_budget", 0)),
                "prediction": str(row.get("prediction", "")),
                "ground_truth": str(row.get("answer", "")),
                "f1": float(row.get("f1", 0.0))
            }
            ex_list.append(ex)
        examples[name] = ex_list
        
    out_path = os.path.join(ANALYSIS_DIR, "failure_examples.json")
    with open(out_path, "w") as f:
        json.dump(examples, f, indent=4)
        
    print(f"Saved failure analysis to {out_path}")

# ==========================================================
# ADAPTIVE VALIDATION
# ==========================================================

def adaptive_validation(df):
    print("\n========== ADAPTIVE VALIDATION ==========\n")
    uaba = df[df["method"] == "UABA"]
    if len(uaba) == 0:
        return
        
    metrics = {}
    
    # Monotonicity and correlation
    metrics["entropy_budget_monotonicity"] = spearmanr(uaba["entropy"], uaba["adaptive_budget"])[0]
    metrics["entropy_token_correlation"] = spearmanr(uaba["entropy"], uaba["used_tokens"])[0]
    
    # Gain on high entropy against multiple baselines
    baselines = ["TopK", "Greedy", "DETR", "CAR"]
    for base in baselines:
        b_df = df[df["method"] == base]
        if len(b_df) > 0 and "query" in uaba.columns:
            merged = pd.merge(uaba, b_df, on=["query", "seed", "base_budget"], suffixes=("_uaba", "_base"))
            if len(merged) > 0:
                ent_med = merged["entropy_uaba"].median()
                hard_mask = merged["entropy_uaba"] >= ent_med
                gain = merged.loc[hard_mask, "f1_uaba"].mean() - merged.loc[hard_mask, "f1_base"].mean()
                metrics[f"high_entropy_gain_over_{base}"] = gain
                metrics[f"adaptive_gain_over_{base}_hard_queries"] = gain
            
    out_df = pd.DataFrame([metrics])
    save_csv(out_df, "adaptive_validation.csv")
    print(out_df)

# ==========================================================
# PARETO FRONTIER BY DATASET
# ==========================================================

def pareto_frontier_by_dataset(df):
    print("\n========== PARETO FRONTIER BY DATASET ==========\n")
    if "dataset" not in df.columns:
        return
        
    all_frontiers = []
    for ds, group in df.groupby("dataset"):
        agg = []
        for method, m_group in group.groupby("method"):
            rec = {
                "dataset": ds,
                "method": method,
                "f1": m_group["f1"].mean() if "f1" in m_group.columns else 0.0,
                "cue": m_group["cue"].mean() if "cue" in m_group.columns else 0.0,
                "used_tokens": m_group["used_tokens"].mean() if "used_tokens" in m_group.columns else 0.0
            }
            agg.append(rec)
            
        frontier = pareto_frontier(agg)
        for f in frontier:
            f["is_pareto"] = True
            all_frontiers.append(f)
            
    if all_frontiers:
        out = pd.DataFrame(all_frontiers)
        save_csv(out, "pareto_frontier_by_dataset.csv")

# ==========================================================
# RUNTIME SCALING ANALYSIS
# ==========================================================

def runtime_scaling_analysis(df):
    print("\n========== RUNTIME SCALING ANALYSIS ==========\n")
    if "total_latency_ms" in df.columns:
        latency_col = "total_latency_ms"
        latency_label = "Latency (ms)"
    elif "generation_latency_ms" in df.columns:
        latency_col = "generation_latency_ms"
        latency_label = "Generation Latency (ms)"
    else:
        return
        
    rows = []
    for method, g in df.groupby("method"):
        rows.append({
            "method": method,
            "mean_latency": g[latency_col].mean(),
            "mean_used_tokens": g[g["used_tokens"].notna()]["used_tokens"].mean() if "used_tokens" in g.columns else 0.0,
            "mean_entropy": g[g["entropy"].notna()]["entropy"].mean() if "entropy" in g.columns else 0.0,
            "mean_f1": g[g["f1"].notna()]["f1"].mean() if "f1" in g.columns else 0.0
        })
        
    if rows:
        out = pd.DataFrame(rows)
        save_csv(out, "runtime_efficiency_tradeoff.csv")
        
        try:
            import matplotlib.pyplot as plt
            import os
            
            pub_dir = os.path.join(ANALYSIS_DIR, "publication_figures")
            os.makedirs(pub_dir, exist_ok=True)
            
            # 1. F1 vs Latency (Method level trade-off)
            plt.figure(figsize=(7, 5))
            for _, r in out.iterrows():
                plt.scatter(r["mean_latency"], r["mean_f1"], label=r["method"], s=100)
                plt.text(r["mean_latency"], r["mean_f1"], f" {r['method']}", fontsize=9)
            plt.xlabel(f"Mean {latency_label}")
            plt.ylabel("Mean F1")
            plt.title("F1 vs Latency Trade-off")
            plt.grid(True)
            plt.savefig(os.path.join(pub_dir, "f1_vs_latency_methods.png"), dpi=300, bbox_inches='tight')
            plt.close()
            
            # Scatter plots for UABA specific scaling
            uaba = df[df["method"] == "UABA"]
            if len(uaba) > 0:
                # 2. Latency vs Entropy
                if "entropy" in uaba.columns:
                    plt.figure(figsize=(7, 5))
                    plt.scatter(uaba["entropy"], uaba[latency_col], alpha=0.3, color='teal')
                    plt.xlabel("Retrieval Entropy")
                    plt.ylabel(latency_label)
                    plt.title("UABA: Latency vs Retrieval Entropy")
                    plt.grid(True)
                    plt.savefig(os.path.join(pub_dir, "latency_vs_entropy_uaba.png"), dpi=300, bbox_inches='tight')
                    plt.close()
                    
                # 3. Latency vs Used Tokens
                if "used_tokens" in uaba.columns:
                    plt.figure(figsize=(7, 5))
                    plt.scatter(uaba["used_tokens"], uaba[latency_col], alpha=0.3, color='orange')
                    plt.xlabel("Used Tokens")
                    plt.ylabel(latency_label)
                    plt.title("UABA: Latency vs Allocated Tokens")
                    plt.grid(True)
                    plt.savefig(os.path.join(pub_dir, "latency_vs_tokens_uaba.png"), dpi=300, bbox_inches='tight')
                    plt.close()
                    
        except Exception as e:
            print(f"Skipping runtime scaling plots: {e}")

# ==========================================================
# SELECTIVE PREDICTION ANALYSIS
# ==========================================================

def selective_prediction_analysis(df):
    print("\n========== SELECTIVE PREDICTION ANALYSIS ==========\n")
    uaba = df[df["method"] == "UABA"]
    if len(uaba) == 0:
        return
        
    if "entropy" not in uaba.columns or "f1" not in uaba.columns:
        return
        
    sorted_df = uaba.sort_values(by="entropy", ascending=True)
    total = len(sorted_df)
    
    rows = []
    for i in range(1, 101):
        coverage = i / 100.0
        n_cov = int(total * coverage)
        if n_cov == 0:
            continue
            
        covered = sorted_df.iloc[:n_cov]
        f1_cov = covered["f1"].mean()
        
        rows.append({
            "coverage": coverage,
            "retained_f1": f1_cov,
            "selective_risk": 1.0 - f1_cov,
            "abstention_frequency": 1.0 - coverage
        })
        
    if rows:
        out = pd.DataFrame(rows)
        save_csv(out, "risk_coverage_curve.csv")
        
        try:
            import matplotlib.pyplot as plt
            import os
            
            pub_dir = os.path.join(ANALYSIS_DIR, "publication_figures")
            os.makedirs(pub_dir, exist_ok=True)
            
            # Coverage vs Accuracy (F1)
            plt.figure(figsize=(7, 5))
            plt.plot(out["coverage"], out["retained_f1"], color='blue', linewidth=2)
            plt.xlabel("Coverage (Proportion of Answered Queries)")
            plt.ylabel("Retained F1")
            plt.title("Selective Prediction: Coverage vs Accuracy")
            plt.grid(True)
            plt.savefig(os.path.join(pub_dir, "selective_f1_vs_coverage.png"), dpi=300, bbox_inches='tight')
            plt.close()
            
            # Abstention vs Accuracy
            plt.figure(figsize=(7, 5))
            plt.plot(out["abstention_frequency"], out["retained_f1"], color='purple', linewidth=2)
            plt.xlabel("Abstention Frequency")
            plt.ylabel("Retained F1")
            plt.title("Selective Prediction: Abstention vs Accuracy")
            plt.grid(True)
            plt.savefig(os.path.join(pub_dir, "abstention_vs_accuracy.png"), dpi=300, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            print(f"Skipping selective prediction plots: {e}")

# ==========================================================
# UNCERTAINTY STRATIFICATION
# ==========================================================

def uncertainty_stratification_analysis(df):
    print("\n========== UNCERTAINTY STRATIFICATION ==========\n")
    uaba = df[df["method"] == "UABA"].copy()
    if len(uaba) == 0:
        return
        
    try:
        uaba["entropy_decile"] = pd.qcut(uaba["entropy"], 10, labels=False, duplicates="drop")
        deciles = uaba.groupby("entropy_decile").agg({
            "f1": "mean",
            "em": "mean" if "em" in uaba.columns else "max",
            "used_tokens": "mean",
            "adaptive_budget": "mean",
            "entropy": "mean"
        }).reset_index()
        save_csv(deciles, "accuracy_by_entropy_decile.csv")
    except:
        pass

# ==========================================================
# ADAPTIVE PAIRWISE ANALYSIS
# ==========================================================

def adaptive_pairwise_analysis(df):
    print("\n========== ADAPTIVE PAIRWISE ANALYSIS ==========\n")
    uaba = df[df["method"] == "UABA"]
    if len(uaba) == 0 or "query" not in uaba.columns:
        return
        
    baselines = ["DETR", "CAR", "Greedy", "TopK"]
    rows = []
    
    for base in baselines:
        b_df = df[df["method"] == base]
        if len(b_df) == 0:
            continue
            
        merged = pd.merge(uaba, b_df, on=["query", "seed", "base_budget"], suffixes=("_uaba", "_base"))
        if len(merged) == 0:
            continue
            
        try:
            t_stat, p_ttest = ttest_rel(merged["f1_uaba"], merged["f1_base"])
            w_stat, p_wilcoxon = wilcoxon(merged["f1_uaba"], merged["f1_base"])
        except:
            p_ttest, p_wilcoxon = 1.0, 1.0
            
        ent_med = merged["entropy_uaba"].median()
        hard_mask = merged["entropy_uaba"] >= ent_med
        
        hard_diffs = merged.loc[hard_mask, "f1_uaba"] - merged.loc[hard_mask, "f1_base"]
        hard_gain = hard_diffs.mean()
        hard_ci = bootstrap_ci(hard_diffs)
        
        token_diffs = merged["used_tokens_base"] - merged["used_tokens_uaba"]
        token_eff = token_diffs.mean()
        token_ci = bootstrap_ci(token_diffs)
        
        rows.append({
            "baseline": base,
            "f1_p_ttest": p_ttest,
            "f1_p_wilcoxon": p_wilcoxon,
            "hard_query_f1_gain": hard_gain,
            "hard_gain_ci_lower": hard_ci["lower"],
            "hard_gain_ci_upper": hard_ci["upper"],
            "token_efficiency_gain": token_eff,
            "token_eff_ci_lower": token_ci["lower"],
            "token_eff_ci_upper": token_ci["upper"]
        })
        
    if rows:
        out = pd.DataFrame(rows)
        save_csv(out, "adaptive_pairwise_analysis.csv")

# ==========================================================
# CALIBRATE UNCERTAINTY WEIGHTS
# ==========================================================

def calibrate_uncertainty_weights(df):
    # Optional utility to tune UABA_ENTROPY_WEIGHT and UABA_RETRIEVAL_CERTAINTY_WEIGHT
    print("\n========== CALIBRATE UNCERTAINTY WEIGHTS ==========\n")
    print("Methodological Note: Use this function to run grid search over [0.0, 1.0] ")
    print("for entropy_weight and certainty_weight on a validation split.")
    print("Objective: Maximize AUROC or Minimize ECE.")

# ==========================================================
# EXPORT METHODOLOGY SUMMARY
# ==========================================================

def export_methodology_formulation():
    print("\n========== EXPORT METHODOLOGY ==========\n")
    summary = """Uncertainty-Aware Budget Allocation (UABA) Methodology Summary

1. Uncertainty Estimation
UABA does not rely on generative LLM confidence. Instead, it computes a hybrid retrieval uncertainty proxy combining:
- Normalized Retrieval Entropy: Measuring distribution ambiguity.
- Retrieval Score Sharpness: Measuring top-k score concentration (z-score sigmoid).
These are linearly fused via UABA_ENTROPY_WEIGHT and UABA_RETRIEVAL_CERTAINTY_WEIGHT.

2. Adaptive Budgeting
The budget expands log-linearly as a function of the hybrid retrieval uncertainty, bounded by BASE_BUDGET and UABA_MAX_BUDGET.

3. Utility Optimization
A submodular-inspired greedy allocation maximizes marginal utility over cost.
Utility = Relevance + (alpha * Support) + (mu * Coverage) + (beta * Novelty)
The selection terminates when marginal density drops below 0, or the adaptive budget is exhausted.
"""
    
    pub_dir = os.path.join(ANALYSIS_DIR, "publication_figures")
    os.makedirs(pub_dir, exist_ok=True)
    out_path = os.path.join(pub_dir, "methodology_summary.txt")
    
    with open(out_path, "w") as f:
        f.write(summary)
    
    print(f"Saved methodology summary to {out_path}")

# ==========================================================
# MAIN
# ==========================================================

def run_analysis():

    print(
        "\n========== "
        "UABA ANALYSIS "
        "==========\n"
    )

    df = load_results()

    df = add_entropy_bins(df)

    df = compute_ber(df)

    adaptive_allocation_gain(df)
    
    entropy_bin_analysis(df)

    entropy_budget_correlation(df)
    
    entropy_calibration_metrics(df)
    
    adaptive_validation(df)
    
    pareto_frontier_by_dataset(df)
    
    runtime_scaling_analysis(df)
    
    selective_prediction_analysis(df)
    
    uncertainty_stratification_analysis(df)
    
    adaptive_pairwise_analysis(df)
    
    calibrate_uncertainty_weights(df)
    
    export_methodology_formulation()

    # ------------------------------------------------------
    
    # scaling_law_analysis(df)

    # saturation_analysis(df)

    pareto_analysis(df)

    dataset_generalization(df)

    unknown_answer_analysis(df)

    statistical_significance(df)
    
    seed_robustness_analysis(df)
    
    retrieval_and_entropy_validation(df)
    
    failure_analysis(df)
    
    # ------------------------------------------------------
    # PUBLICATION POLISH
    # ------------------------------------------------------
    
    pub_dir = os.path.join(ANALYSIS_DIR, "publication_figures")
    os.makedirs(pub_dir, exist_ok=True)
    
    if "method" in df.columns and "f1" in df.columns:
        summary = df.groupby("method")[["f1", "used_tokens"]].mean().reset_index()
        save_csv(summary, "summary_tables.csv")

    print(
        "\n========== "
        "ANALYSIS COMPLETE "
        "==========\n"
    )

# ==========================================================
# ENTRY
# ==========================================================

if __name__ == "__main__":

    run_analysis()