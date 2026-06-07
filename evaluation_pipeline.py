# ==========================================================
# UABA EVALUATION PIPELINE
# ==========================================================
#
# Uncertainty-Aware Utility Optimization
# for Retrieval-Augmented LLM Systems
#
# Features
# --------
# - Comprehensive evaluation
# - Entropy-bin analysis
# - Adaptive budget analysis
# - Method comparison
# - Utility-efficiency evaluation
# - Statistical summaries
# - Pareto-style analysis
#
# ==========================================================

import os
import json
import numpy as np
import pandas as pd

from scipy.stats import ttest_ind

from metrics import (
    aggregate_metrics
)

from config import (

    RESULTS_DIR,

    EVAL_DIR,

    ENABLE_ENTROPY_ANALYSIS,

    ENABLE_BUDGET_ANALYSIS,

    ENABLE_METHOD_COMPARISON,

    ENTROPY_BINS
)

# ==========================================================
# CREATE DIR
# ==========================================================

os.makedirs(
    EVAL_DIR,
    exist_ok=True
)

# ==========================================================
# LOAD RESULTS
# ==========================================================

def load_results(

    path=None
):

    if path is None:

        path = os.path.join(

            RESULTS_DIR,

            "uaba_results.csv"
        )

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Results not found: {path}"
        )

    df = pd.read_csv(path)

    print(
        f"[Evaluation] Loaded {len(df)} rows."
    )

    return df

# ==========================================================
# BASIC SUMMARY
# ==========================================================

def evaluate_overall(df):

    numeric_cols = [

        c for c in df.columns

        if df[c].dtype != "object"
    ]

    grouped = df.groupby(
        "method"
    )[numeric_cols].mean()

    grouped = grouped.round(4)

    save_path = os.path.join(

        EVAL_DIR,

        "overall_summary.csv"
    )

    grouped.to_csv(save_path)

    print(
        f"[Evaluation] Saved overall summary:"
        f" {save_path}"
    )

    return grouped

# ==========================================================
# METHOD COMPARISON
# ==========================================================

def compare_methods(df):

    methods = sorted(
        df["method"].unique()
    )

    rows = []

    for m in methods:

        sub = df[
            df["method"] == m
        ]

        row = {

            "method": m,

            "f1":
                sub["f1"].mean(),

            "em":
                sub["em"].mean(),

            "coverage":
                sub["coverage"].mean(),

            "ruae":
                sub["ruae"].mean(),

            "cue":
                sub["cue"].mean(),

            "mud":
                sub["mud"].mean(),

            "ugt":
                sub["ugt"].mean(),

            "aue":
                sub["aue"].mean(),

            "ecg":
                sub["ecg"].mean(),

            "compression_ratio":
                sub[
                    "compression_ratio"
                ].mean(),

            "token_utilization":
                sub[
                    "token_utilization"
                ].mean(),

            "used_tokens":
                sub[
                    "used_tokens"
                ].mean(),

            "adaptive_budget":
                sub[
                    "adaptive_budget"
                ].mean(),

            "entropy":
                sub[
                    "entropy"
                ].mean()
        }

        rows.append(row)

    out = pd.DataFrame(rows)

    out = out.round(4)

    save_path = os.path.join(

        EVAL_DIR,

        "method_comparison.csv"
    )

    out.to_csv(
        save_path,
        index=False
    )

    print(
        f"[Evaluation] Saved method comparison:"
        f" {save_path}"
    )

    return out

# ==========================================================
# ENTROPY BIN ANALYSIS
# ==========================================================

def entropy_bin_analysis(df):

    bins = ENTROPY_BINS

    labels = []

    for i in range(len(bins)-1):

        labels.append(
            f"{bins[i]:.1f}-{bins[i+1]:.1f}"
        )

    df["entropy_bin"] = pd.cut(

        df["entropy"],

        bins=bins,

        labels=labels,

        include_lowest=True
    )

    grouped = df.groupby(

        ["method", "entropy_bin"]

    ).agg({

        "f1": "mean",

        "em": "mean",

        "coverage": "mean",

        "ruae": "mean",

        "cue": "mean",

        "ugt": "mean",

        "aue": "mean",

        "adaptive_budget": "mean",

        "used_tokens": "mean",

        "token_utilization": "mean"

    })

    grouped = grouped.round(4)

    save_path = os.path.join(

        EVAL_DIR,

        "entropy_analysis.csv"
    )

    grouped.to_csv(save_path)

    print(
        f"[Evaluation] Saved entropy analysis:"
        f" {save_path}"
    )

    return grouped

# ==========================================================
# BUDGET ANALYSIS
# ==========================================================

def budget_analysis(df):

    grouped = df.groupby(

        ["method", "base_budget"]

    ).agg({

        "f1": "mean",

        "em": "mean",

        "coverage": "mean",

        "ruae": "mean",

        "cue": "mean",

        "ugt": "mean",

        "aue": "mean",

        "adaptive_budget": "mean",

        "used_tokens": "mean"

    })

    grouped = grouped.round(4)

    save_path = os.path.join(

        EVAL_DIR,

        "budget_analysis.csv"
    )

    grouped.to_csv(save_path)

    print(
        f"[Evaluation] Saved budget analysis:"
        f" {save_path}"
    )

    return grouped

# ==========================================================
# DATASET ANALYSIS
# ==========================================================

def dataset_analysis(df):

    grouped = df.groupby(

        ["dataset", "method"]

    ).agg({

        "f1": "mean",

        "em": "mean",

        "coverage": "mean",

        "ruae": "mean",

        "cue": "mean",

        "adaptive_budget": "mean",

        "used_tokens": "mean"

    })

    grouped = grouped.round(4)

    save_path = os.path.join(

        EVAL_DIR,

        "dataset_analysis.csv"
    )

    grouped.to_csv(save_path)

    print(
        f"[Evaluation] Saved dataset analysis:"
        f" {save_path}"
    )

    return grouped

# ==========================================================
# PARETO ANALYSIS
# ==========================================================

def pareto_analysis(df):

    rows = []

    methods = sorted(
        df["method"].unique()
    )

    for m in methods:

        sub = df[
            df["method"] == m
        ]

        rows.append({

            "method":
                m,

            "avg_f1":
                sub["f1"].mean(),

            "avg_tokens":
                sub["used_tokens"].mean(),

            "avg_ruae":
                sub["ruae"].mean(),

            "avg_cue":
                sub["cue"].mean(),

            "avg_entropy":
                sub["entropy"].mean()
        })

    out = pd.DataFrame(rows)

    out = out.round(4)

    save_path = os.path.join(

        EVAL_DIR,

        "pareto_analysis.csv"
    )

    out.to_csv(
        save_path,
        index=False
    )

    print(
        f"[Evaluation] Saved Pareto analysis:"
        f" {save_path}"
    )

    return out

# ==========================================================
# SIGNIFICANCE TESTING
# ==========================================================

def significance_tests(df):

    methods = sorted(
        df["method"].unique()
    )

    rows = []

    for i in range(len(methods)):

        for j in range(i+1, len(methods)):

            m1 = methods[i]
            m2 = methods[j]

            a = df[
                df["method"] == m1
            ]["f1"]

            b = df[
                df["method"] == m2
            ]["f1"]

            tstat, pvalue = ttest_ind(

                a,
                b,
                equal_var=False
            )

            rows.append({

                "method_1": m1,

                "method_2": m2,

                "t_stat":
                    float(tstat),

                "p_value":
                    float(pvalue)
            })

    out = pd.DataFrame(rows)

    out = out.round(6)

    save_path = os.path.join(

        EVAL_DIR,

        "significance_tests.csv"
    )

    out.to_csv(
        save_path,
        index=False
    )

    print(
        f"[Evaluation] Saved significance tests:"
        f" {save_path}"
    )

    return out

# ==========================================================
# TOP EXAMPLES
# ==========================================================

def save_top_examples(

    df,

    topn=25
):

    cols = [

        "query",

        "answer",

        "prediction",

        "method",

        "f1",

        "em",

        "coverage",

        "entropy",

        "adaptive_budget",

        "used_tokens"
    ]

    cols = [

        c for c in cols

        if c in df.columns
    ]

    best = df.sort_values(

        by="f1",

        ascending=False
    )

    best = best[cols].head(topn)

    save_path = os.path.join(

        EVAL_DIR,

        "top_examples.csv"
    )

    best.to_csv(
        save_path,
        index=False
    )

    print(
        f"[Evaluation] Saved top examples:"
        f" {save_path}"
    )

# ==========================================================
# FULL PIPELINE
# ==========================================================

def run_evaluation():

    print(
        "\n========== "
        "UABA EVALUATION "
        "==========\n"
    )

    df = load_results()

    # ------------------------------------------------------
    # OVERALL
    # ------------------------------------------------------

    evaluate_overall(df)

    # ------------------------------------------------------
    # METHODS
    # ------------------------------------------------------

    if ENABLE_METHOD_COMPARISON:

        compare_methods(df)

    # ------------------------------------------------------
    # ENTROPY
    # ------------------------------------------------------

    if ENABLE_ENTROPY_ANALYSIS:

        entropy_bin_analysis(df)

    # ------------------------------------------------------
    # BUDGET
    # ------------------------------------------------------

    if ENABLE_BUDGET_ANALYSIS:

        budget_analysis(df)

    # ------------------------------------------------------
    # DATASETS
    # ------------------------------------------------------

    dataset_analysis(df)

    # ------------------------------------------------------
    # PARETO
    # ------------------------------------------------------

    pareto_analysis(df)

    # ------------------------------------------------------
    # SIGNIFICANCE
    # ------------------------------------------------------

    significance_tests(df)

    # ------------------------------------------------------
    # EXAMPLES
    # ------------------------------------------------------

    save_top_examples(df)

    print(
        "\n========== "
        "EVALUATION COMPLETE "
        "==========\n"
    )

# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    run_evaluation()
