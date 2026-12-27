"""Publication-quality plotting suite for NCD-Gate truly nested benchmarks."""

from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    plt.rcParams.update({"figure.dpi": 200, "savefig.dpi": 300, "savefig.bbox": "tight"})


def _save(fig: plt.Figure, plots_dir: str, name: str) -> None:
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, f"{name}.png"))
    fig.savefig(os.path.join(plots_dir, f"{name}.pdf"))
    plt.close(fig)


def generate_nested_plots(
    tag: str,
    results_dir: str = "results",
    analysis_dir: str = "legacy/pilot/analysis",
    plots_dir: str = "legacy/pilot/plots",
) -> None:
    _style()
    os.makedirs(plots_dir, exist_ok=True)
    pol_path = os.path.join(results_dir, f"policies_test_{tag}.csv")
    sum_path = os.path.join(analysis_dir, f"policy_summary_{tag}.csv")
    cal_path = os.path.join(analysis_dir, f"calibration_ablation_{tag}.csv")
    stab_path = os.path.join(analysis_dir, f"stability_diagnostics_{tag}.csv")

    if os.path.exists(sum_path):
        sdf = pd.read_csv(sum_path)
        fig, ax = plt.subplots(figsize=(8.6, 5.2))
        colors = {
            "NCD-Gate": "#d62728",
            "NCD-Gate-3Action": "#8c1515",
            "AB-RAG-TF": "#ff7f0e",
            "AB-RAG (Learned)": "#e377c2",
            "Sufficient-Context-Gate": "#17becf",
            "Axiomatic-UE Gate": "#bcbd22",
            "Adaptive-k": "#2ca02c",
            "Confidence-Only Gate": "#9467bd",
            "TopK": "#1f77b4",
            "UABA-Orig": "#7f7f7f",
        }
        for _, r in sdf.iterrows():
            p = r["policy"]
            c = colors.get(p, "#555555")
            sz = 130 if p in ("NCD-Gate", "NCD-Gate-3Action") else (90 if p in colors else 50)
            ax.scatter(r["input_tokens_total"], r["f1"], color=c, s=sz, alpha=0.92, zorder=4 if p.startswith("NCD-Gate") else 3)
            if p in colors or p.startswith("Fixed-k"):
                ax.annotate(p, (r["input_tokens_total"], r["f1"]), xytext=(5, 4), textcoords="offset points", fontsize=7.5)
        ax.set_xlabel("Mean Cumulative Input Tokens (All Policy SLM Calls)")
        ax.set_ylabel("Mean QA F1 Score")
        ax.set_title(f"Quality–Cost Frontier ({tag})")
        _save(fig, plots_dir, f"ncd_01_cost_frontier_{tag}")

    if os.path.exists(cal_path):
        cdf = pd.read_csv(cal_path)
        sub = cdf[cdf["subset"] == "all_depths"].sort_values("auroc", ascending=True)
        fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
        sns.barplot(data=sub, y="model_name", x="auroc", ax=axes[0], color="#1f77b4")
        axes[0].set_title(f"Error Detection AUROC ({tag})")
        axes[0].set_xlabel("AUROC (higher is better)")
        axes[0].set_ylabel("")
        sns.barplot(data=sub, y="model_name", x="aurc", ax=axes[1], color="#d62728")
        axes[1].set_title(f"Risk–Coverage AURC ({tag})")
        axes[1].set_xlabel("AURC (lower is better)")
        axes[1].set_ylabel("")
        _save(fig, plots_dir, f"ncd_02_calibration_ablation_{tag}")

    if os.path.exists(stab_path):
        st = pd.read_csv(stab_path)
        if "transition_slice" in st.columns:
            st = st[st["transition_slice"] == "all_transitions"].copy()
        if len(st):
            fig, ax = plt.subplots(figsize=(7.6, 4.4))
            x = np.arange(len(st))
            w = 0.36
            ax.bar(x - w / 2, st["mean_f1"], width=w, label="Mean F1", color="#2ca02c")
            ax.bar(x + w / 2, st["error_rate"], width=w, label="Error Rate (F1<0.5)", color="#d62728")
            ax.set_xticks(x)
            ax.set_xticklabels([f"{r}\n(n={int(c)})" for r, c in zip(st["stability_regime"], st["count"])], fontsize=9)
            ax.set_ylim(0.0, 1.05)
            ax.set_title(f"4-Regime Cross-Depth Stability × Grounding Diagnostic ({tag})")
            ax.legend(frameon=True)
            _save(fig, plots_dir, f"ncd_03_stability_regimes_{tag}")

    if os.path.exists(pol_path):
        pdf = pd.read_csv(pol_path)
        keep = [p for p in ("Fixed-k1", "Fixed-k2", "Fixed-k4", "TopK", "UABA-Orig", "Adaptive-k", "Confidence-Only Gate", "AB-RAG-TF", "AB-RAG (Learned)", "Sufficient-Context-Gate", "Axiomatic-UE Gate", "NCD-Gate", "NCD-Gate-3Action") if p in pdf["policy"].unique()]
        piv = pdf[pdf["policy"].isin(keep)].pivot_table(index="policy", columns="dataset", values="f1", aggfunc="mean")
        fig, ax = plt.subplots(figsize=(8.2, 4.8))
        sns.heatmap(piv, annot=True, fmt=".3f", cmap="YlGnBu", ax=ax, cbar_kws={"label": "Mean F1"})
        ax.set_title(f"Per-Dataset F1 Comparison ({tag})")
        ax.set_xlabel("Dataset")
        ax.set_ylabel("Policy")
        _save(fig, plots_dir, f"ncd_04_dataset_heatmap_{tag}")

    crc_path = os.path.join(analysis_dir, f"crc_audit_{tag}.csv")
    if os.path.exists(crc_path):
        crc_df = pd.read_csv(crc_path)
        if len(crc_df):
            fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3))
            for mode, grp in crc_df.groupby("mode"):
                g = grp.sort_values("alpha")
                axes[0].plot(g["alpha"], g["empirical_marginal_risk"], marker="o", label=f"{mode} marginal risk")
                axes[0].plot(g["alpha"], g["conditional_selective_risk"], marker="s", linestyle="--", label=f"{mode} cond. risk")
                axes[1].plot(g["alpha"], g["crc_accept_rate"], marker="o", label=f"{mode} CRC accept rate")
                axes[1].plot(g["alpha"], g["overall_f1"], marker="^", linestyle=":", label=f"{mode} overall F1")
            max_a = max(0.35, float(crc_df["alpha"].max()) + 0.05)
            axes[0].plot([0, max_a], [0, max_a], "k:", label="Target y = alpha")
            axes[0].set_xlabel("Target Risk Bound alpha")
            axes[0].set_ylabel("Empirical Risk")
            axes[0].set_title(f"CRC Guarantee Audit ({tag})")
            axes[0].legend(fontsize=7.5)
            axes[1].set_xlabel("Target Risk Bound alpha")
            axes[1].set_ylabel("Rate / Score")
            axes[1].set_title(f"CRC Accept Rate vs Overall F1 ({tag})")
            axes[1].legend(fontsize=7.5)
            _save(fig, plots_dir, f"ncd_05_crc_risk_coverage_{tag}")

    print(f"[Plotting] Saved NCD-Gate plots for tag={tag} under {plots_dir}/")


def main() -> None:
    p = argparse.ArgumentParser(description="Generate NCD-Gate publication plots")
    p.add_argument("--tag", type=str, default="flan_t5_portion")
    p.add_argument("--results-dir", type=str, default="results")
    p.add_argument("--analysis-dir", type=str, default="legacy/pilot/analysis")
    p.add_argument("--plots-dir", type=str, default="legacy/pilot/plots")
    args = p.parse_args()
    generate_nested_plots(args.tag, args.results_dir, args.analysis_dir, args.plots_dir)


if __name__ == "__main__":
    main()
