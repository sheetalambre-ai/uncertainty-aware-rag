# ==========================================================
# UABA PUBLICATION-GRADE PLOTTING
# ==========================================================
#
# Uncertainty-Aware Utility Optimization
# for Retrieval-Augmented LLM Systems
#
# FINAL VISUALIZATION SUITE
#
# ==========================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr

from config import (
    RESULTS_DIR,
    PLOTS_DIR,
    PLOT_DPI
)

# ==========================================================
# SETUP & STYLING
# ==========================================================

os.makedirs(PLOTS_DIR, exist_ok=True)

def style_plot():
    sns.set_theme(style="whitegrid", rc={"grid.alpha": 0.5})
    plt.rcParams.update({
        "font.size": 14,
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "figure.titlesize": 18,
        "figure.dpi": PLOT_DPI,
        "savefig.dpi": PLOT_DPI,
        "savefig.bbox": "tight"
    })

# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def savefig(name, fig=None):
    if fig is None:
        fig = plt.gcf()
    
    fig.tight_layout()
    png_path = os.path.join(PLOTS_DIR, f"{name}.png")
    pdf_path = os.path.join(PLOTS_DIR, f"{name}.pdf")
    
    fig.savefig(png_path)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"[Plotting] Saved: {name} (.png, .pdf)")

def load_results():
    path = os.path.join(RESULTS_DIR, "uaba_results.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Results not found: {path}")
    df = pd.read_csv(path)
    print(f"[Plotting] Loaded {len(df)} rows.")
    return df

def bootstrap_ci(values, n_boot=1000, ci=95):
    vals = np.array(values)
    vals = vals[~np.isnan(vals)]
    if len(vals) < 2:
        if len(vals) == 1:
            return float(vals[0]), 0.0, 0.0
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(42)
    samples = rng.choice(vals, size=(n_boot, len(vals)), replace=True)
    means = np.mean(samples, axis=1)
    lower = np.percentile(means, (100 - ci) / 2)
    upper = np.percentile(means, 100 - (100 - ci) / 2)
    mean = np.mean(vals)
    return float(mean), float(mean - lower), float(upper - mean)

def get_ci_errors(group, col):
    means = []
    err_low = []
    err_high = []
    keys = []
    for k, sub in group:
        m, l, h = bootstrap_ci(sub[col].values)
        means.append(m)
        err_low.append(l)
        err_high.append(h)
        keys.append(k)
    return keys, np.array(means), np.vstack([err_low, err_high])

# ==========================================================
# PLOTS
# ==========================================================

# 1. METHOD RANKING HEATMAP
def plot_method_ranking_heatmap(df):
    metrics = ["f1", "em", "cue", "ugt", "ruae", "ecg", "compression_ratio"]
    metrics = [m for m in metrics if m in df.columns]
    if not metrics: return
    
    grouped = df.groupby("method")[metrics].mean(numeric_only=True)
    # Normalize columns for heatmap colors
    norm_df = (grouped - grouped.min()) / (grouped.max() - grouped.min() + 1e-12)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(norm_df, annot=grouped, cmap="YlGnBu", fmt=".3f", ax=ax, cbar_kws={'label': 'Normalized Score'})
    ax.set_title("Method Ranking Heatmap")
    ax.set_ylabel("Method")
    ax.set_xlabel("Metric")
    plt.xticks(rotation=45, ha='right')
    savefig("01_method_ranking_heatmap", fig)

# 2. PARETO FRONTIER VISUALIZATION
def plot_pareto_frontier(df):
    if "used_tokens" not in df.columns or "f1" not in df.columns: return
    grouped = df.groupby("method")[["used_tokens", "f1"]].mean(numeric_only=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for method, row in grouped.iterrows():
        color = "red" if "UABA" in method else "blue"
        ax.scatter(row["used_tokens"], row["f1"], c=color, s=150, alpha=0.8, label=method if "UABA" in method else "_nolegend_")
        ax.annotate(method, (row["used_tokens"], row["f1"]), xytext=(7, 7), textcoords="offset points", fontsize=11)
    
    points = grouped.values
    is_pareto = np.ones(points.shape[0], dtype=bool)
    for i, c in enumerate(points):
        dominated = False
        for j, other in enumerate(points):
            if i == j: continue
            if other[0] <= c[0] and other[1] >= c[1] and (other[0] < c[0] or other[1] > c[1]):
                dominated = True
                break
        is_pareto[i] = not dominated
    
    p_points = points[is_pareto]
    p_points = p_points[p_points[:, 0].argsort()]
    
    ax.plot(p_points[:, 0], p_points[:, 1], "k--", alpha=0.6, linewidth=2, label="Pareto Frontier")
    
    ax.set_title("Pareto Frontier: Quality vs Tokens")
    ax.set_xlabel("Average Used Tokens")
    ax.set_ylabel("Average F1 Score")
    
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc="lower right")
    savefig("02_pareto_frontier", fig)

# 3. ENTROPY BIN PERFORMANCE
def plot_entropy_bin_performance(df):
    if "entropy" not in df.columns or "f1" not in df.columns: return
    bins = [0, 0.33, 0.66, 1.0]
    labels = ["Low", "Medium", "High"]
    df["entropy_bin"] = pd.cut(df["entropy"], bins=bins, labels=labels, include_lowest=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for method in sorted(df["method"].unique()):
        sub = df[df["method"] == method]
        grouped = sub.groupby("entropy_bin", observed=False)
        keys, means, errs = get_ci_errors(grouped, "f1")
        
        ax.errorbar(keys, means, yerr=errs, marker='o', capsize=5, label=method, alpha=0.8, linewidth=2)
    
    ax.set_title("F1 Performance across Entropy Bins")
    ax.set_xlabel("Retrieval Entropy (Uncertainty)")
    ax.set_ylabel("Average F1 Score")
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    savefig("03_entropy_bin_performance", fig)

# 4. TOKEN EFFICIENCY TRADEOFF
def plot_token_efficiency_tradeoff(df):
    if not {"used_tokens", "f1", "cue"}.issubset(df.columns): return
    grouped = df.groupby("method")[["used_tokens", "f1", "cue"]].mean(numeric_only=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(grouped["used_tokens"], grouped["f1"], s=grouped["cue"] * 50, alpha=0.7, c=range(len(grouped)), cmap="viridis")
    
    for method, row in grouped.iterrows():
        ax.annotate(method, (row["used_tokens"], row["f1"]), xytext=(7, 7), textcoords="offset points", fontsize=11)
        
    ax.set_title("Token Efficiency Tradeoff (Size = CUE)")
    ax.set_xlabel("Average Used Tokens")
    ax.set_ylabel("Average F1 Score")
    savefig("04_token_efficiency_tradeoff", fig)

# 5. BUDGET UTILIZATION HISTOGRAM
def plot_budget_utilization_histogram(df):
    if "adaptive_budget" not in df.columns or "base_budget" not in df.columns: return
    
    uaba_df = df[df["method"] == "UABA"].copy()
    if len(uaba_df) == 0: return
    
    uaba_df["budget_ratio"] = uaba_df["adaptive_budget"] / np.maximum(uaba_df["base_budget"], 1)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(uaba_df["budget_ratio"], bins=30, kde=True, ax=ax, color="purple")
    ax.axvline(1.0, color="red", linestyle="--", linewidth=2, label="Base Budget Limit (1.0)")
    ax.set_title("UABA Adaptive Budget Utilization Distribution")
    ax.set_xlabel("Ratio (Adaptive Budget / Base Budget)")
    ax.set_ylabel("Frequency")
    ax.legend()
    savefig("05_budget_utilization_histogram", fig)

# 6. RETRIEVAL UNCERTAINTY ANALYSIS
def plot_retrieval_uncertainty_analysis(df):
    if "entropy" not in df.columns: return
    uaba_df = df[df["method"] == "UABA"]
    if len(uaba_df) == 0: return
    
    targets = ["f1", "adaptive_budget", "coverage"]
    targets = [t for t in targets if t in df.columns]
    if not targets: return
    
    fig, axes = plt.subplots(1, len(targets), figsize=(6 * len(targets), 5))
    if len(targets) == 1: axes = [axes]
    
    for i, t in enumerate(targets):
        x = uaba_df["entropy"].values
        y = uaba_df[t].values
        valid = ~np.isnan(x) & ~np.isnan(y)
        if not np.any(valid): continue
        x, y = x[valid], y[valid]
        
        sns.regplot(x=x, y=y, ax=axes[i], scatter_kws={'alpha':0.3}, line_kws={'color': 'red'})
        axes[i].set_xlabel("Retrieval Entropy")
        axes[i].set_ylabel(t.capitalize())
        
        if len(x) > 1 and np.std(x) > 1e-12 and np.std(y) > 1e-12:
            pear, p_pear = pearsonr(x, y)
            spear, p_spear = spearmanr(x, y)
            axes[i].set_title(f"Entropy vs {t}\nPearson: {pear:.3f} | Spearman: {spear:.3f}")
        else:
            axes[i].set_title(f"Entropy vs {t}")
            
    savefig("06_retrieval_uncertainty_analysis", fig)

# 7. METHOD STABILITY PLOT
def plot_method_stability(df):
    if "seed" not in df.columns or "f1" not in df.columns: return
    
    if "id" in df.columns and "dataset" in df.columns:
        std_df = df.groupby(["method", "dataset", "id"])["f1"].std().reset_index()
        mean_std = std_df.groupby("method")["f1"].mean().sort_values()
    else:
        mean_std = df.groupby("method")["f1"].std().sort_values()
        
    fig, ax = plt.subplots(figsize=(10, 6))
    mean_std.plot(kind="bar", ax=ax, color="teal", alpha=0.8)
    ax.set_title("Method Stability (Lower Variance is Better)")
    ax.set_xlabel("Method")
    ax.set_ylabel("Average Std Dev of F1 across Seeds")
    plt.xticks(rotation=45, ha='right')
    savefig("07_method_stability", fig)

# 8. ABLATION IMPACT CHART
def plot_ablation_impact(df):
    if "f1" not in df.columns: return
    grouped = df.groupby("method")["f1"].mean()
    
    if "UABA" not in grouped: return
    base_f1 = grouped["UABA"]
    
    ablations = [m for m in grouped.index if m.startswith("UABA-")]
    if not ablations: return
    
    deltas = {m: grouped[m] - base_f1 for m in ablations}
    
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#d62728" if d < 0 else "#2ca02c" for d in deltas.values()]
    ax.bar(deltas.keys(), deltas.values(), color=colors, alpha=0.8)
    ax.axhline(0, color="black", linestyle="-", linewidth=2)
    ax.set_title("Ablation Impact (Delta from full UABA)")
    ax.set_xlabel("Ablation Variant")
    ax.set_ylabel("F1 Delta")
    plt.xticks(rotation=45, ha='right')
    
    for i, v in enumerate(deltas.values()):
        ax.text(i, v + (0.005 if v >= 0 else -0.015), f"{v:.3f}", ha='center', va='bottom' if v >= 0 else 'top', fontsize=12)
        
    savefig("08_ablation_impact", fig)

# 9. DATASET GENERALIZATION
def plot_dataset_generalization(df):
    if "dataset" not in df.columns or "f1" not in df.columns: return
    
    grouped = df.groupby(["dataset", "method"])["f1"].mean().unstack("method")
    
    fig, ax = plt.subplots(figsize=(12, 6))
    grouped.plot(kind="bar", ax=ax, width=0.8, alpha=0.85)
    ax.set_title("Dataset Generalization (F1 Score)")
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Average F1 Score")
    plt.xticks(rotation=0)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    savefig("09_dataset_generalization", fig)

# 10. CALIBRATION / CONFIDENCE PLOT
def plot_calibration_confidence(df):
    if "entropy" not in df.columns or "em" not in df.columns: return
    bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    labels = ["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]
    df["entropy_bin_fine"] = pd.cut(df["entropy"], bins=bins, labels=labels, include_lowest=True)
    
    uaba_df = df[df["method"] == "UABA"]
    if len(uaba_df) == 0: return
    
    grouped = uaba_df.groupby("entropy_bin_fine", observed=False)
    keys, means, errs = get_ci_errors(grouped, "em")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.errorbar(keys, means, yerr=errs, marker='s', capsize=5, color="darkorange", linewidth=2, markersize=8)
    ax.set_title("Calibration: Entropy vs Exact Match (UABA)")
    ax.set_xlabel("Entropy Bin (Uncertainty)")
    ax.set_ylabel("Exact Match Probability")
    savefig("10_calibration_confidence", fig)

# ==========================================================
# MAIN
# ==========================================================

def run_plots():
    print("\n========== UABA PUBLICATION PLOTTING ==========\n")
    
    style_plot()
    
    try:
        df = load_results()
    except Exception as e:
        print(f"Error loading results: {e}")
        return

    plot_method_ranking_heatmap(df)
    plot_pareto_frontier(df)
    plot_entropy_bin_performance(df)
    plot_token_efficiency_tradeoff(df)
    plot_budget_utilization_histogram(df)
    plot_retrieval_uncertainty_analysis(df)
    plot_method_stability(df)
    plot_ablation_impact(df)
    plot_dataset_generalization(df)
    plot_calibration_confidence(df)
    
    print("\n========== PLOTTING COMPLETE ==========\n")

if __name__ == "__main__":
    run_plots()