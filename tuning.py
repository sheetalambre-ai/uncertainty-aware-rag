# ==========================================================
# UABA TUNING
# ==========================================================
#
# Uncertainty-Aware Utility Optimization
# for Retrieval-Augmented LLM Systems
#
# HYPERPARAMETER TUNING
#
# Features
# --------
# - Adaptive budget tuning
# - Entropy calibration
# - Utility-density optimization
# - Retrieval uncertainty tuning
# - Budget-efficiency analysis
# - Lightweight experimental sweeps
# - Reproducible parameter evaluation
# - Statistical configuration ranking
#
# ==========================================================

# Workaround for pyarrow crash in sentence_transformers
try:
    import pyarrow
    import datasets
except ImportError:
    pass

import os
import json
import itertools
import numpy as np
import pandas as pd

from datetime import datetime

from config import (
    RESULTS_DIR
)

# ==========================================================
# OUTPUT DIR
# ==========================================================

TUNING_DIR = os.path.join(
    RESULTS_DIR,
    "tuning"
)

os.makedirs(
    TUNING_DIR,
    exist_ok=True
)

# ==========================================================
# SEARCH SPACE
# ==========================================================

SEARCH_SPACE = {
    "alpha": [0.2, 0.5],
    "beta": [0.2, 0.5],
    "tau": [0.5],
    "mu": [0.15],
    "eta": [0.05, 0.2]
}

# ==========================================================
# PARAM GRID
# ==========================================================

def build_param_grid():

    keys = list(
        SEARCH_SPACE.keys()
    )

    values = [

        SEARCH_SPACE[k]

        for k in keys
    ]

    grid = []

    for combo in itertools.product(*values):

        config = {}

        for k, v in zip(keys, combo):

            config[k] = v

        grid.append(config)

    return grid

# ==========================================================
# SCORE FUNCTION
# ==========================================================

def compute_system_score(row):

    f1 = row.get(
        "f1",
        0.0
    )

    cue = row.get(
        "cue",
        0.0
    )

    ruae = row.get(
        "ruae",
        0.0
    )

    mud = row.get(
        "mud",
        0.0
    )

    compression = row.get(
        "compression_ratio",
        0.0
    )

    ecg = row.get(
        "ecg",
        0.0
    )

    redundancy = row.get(
        "redundancy",
        0.0
    )

    score = (

        0.40 * f1

        +

        0.15 * cue

        +

        0.15 * ruae

        +

        0.10 * mud

        +

        0.10 * compression

        +

        0.10 * ecg

        -

        0.10 * redundancy
    )

    return float(score)

# ==========================================================
# LOAD RESULTS
# ==========================================================

def load_results():

    sweep_path = os.path.join(
        RESULTS_DIR,
        "uaba_sweep_results.csv"
    )
    
    path = sweep_path if os.path.exists(sweep_path) else os.path.join(
        RESULTS_DIR,
        "uaba_results.csv"
    )

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Missing results file: {path}"
        )

    df = pd.read_csv(path)

    print(
        f"[Tuning] Loaded {len(df)} rows from {os.path.basename(path)}."
    )

    return df

# ==========================================================
# FILTER UABA ONLY
# ==========================================================

def filter_uaba(df):

    if "method" not in df.columns:
        return df

    return df[
        df["method"] == "UABA"
    ]

# ==========================================================
# PARAM FILTER
# ==========================================================

def filter_by_params(

    df,

    params
):

    sub = df.copy()

    for k, v in params.items():

        if k in sub.columns:

            sub = sub[
                np.isclose(
                    sub[k],
                    v
                )
            ]

    return sub

# ==========================================================
# CONFIG STABILITY
# ==========================================================

def config_stability(sub):

    if len(sub) <= 1:
        return 0.0

    return float(
        np.std(
            sub["f1"]
        )
    )

# ==========================================================
# EVALUATE CONFIG
# ==========================================================

def evaluate_config(

    df,

    params
):

    sub = filter_by_params(

        df,
        params
    )

    if len(sub) == 0:

        return None

    numeric = sub.mean(
        numeric_only=True
    )

    metrics = numeric.to_dict()

    system_score = compute_system_score(
        metrics
    )

    stability = config_stability(
        sub
    )

    out = {

        **params,

        **metrics,

        "system_score":
            system_score,

        "f1_std":
            stability,

        "num_examples":
            len(sub)
    }

    return out

# ==========================================================
# VALIDATE PARAMS
# ==========================================================

def validate_required_columns(df):

    required = [

        "alpha",
        "beta",
        "tau",
        "mu",
        "eta"
    ]

    missing = [

        c for c in required

        if c not in df.columns
    ]

    if missing:

        raise ValueError(

            "Missing tuning columns: "
            f"{missing}\n\n"
            "Ensure run_experiment.py "
            "logs all UABA hyperparameters."
        )

# ==========================================================
# SAVE JSON
# ==========================================================

def save_json(
    obj,
    path
):

    clean = {}

    for k, v in obj.items():

        if isinstance(v, np.generic):

            clean[k] = float(v)

        else:

            clean[k] = v

    with open(path, "w") as f:

        json.dump(
            clean,
            f,
            indent=2
        )

# ==========================================================
# MAIN TUNING
# ==========================================================

def run_tuning():

    print(
        "\n========== "
        "UABA TUNING "
        "==========\n"
    )

    df = load_results()

    df = filter_uaba(df)

    validate_required_columns(df)

    param_grid = build_param_grid()

    print(
        f"[Tuning] "
        f"Configs: {len(param_grid)}"
    )

    all_results = []

    # ------------------------------------------------------
    # SEARCH
    # ------------------------------------------------------

    for idx, params in enumerate(param_grid):

        print(
            f"[Tuning] "
            f"{idx+1}/{len(param_grid)} "
            f"{params}"
        )

        out = evaluate_config(

            df,

            params
        )

        if out is not None:

            all_results.append(out)

    # ------------------------------------------------------
    # EMPTY
    # ------------------------------------------------------

    if not all_results:

        print(
            "[Tuning] No valid configs found."
        )

        return None

    # ------------------------------------------------------
    # DATAFRAME
    # ------------------------------------------------------

    out_df = pd.DataFrame(
        all_results
    )

    out_df = out_df.sort_values(

        by=[
            "system_score",
            "f1"
        ],

        ascending=False
    )

    # ------------------------------------------------------
    # TIMESTAMP
    # ------------------------------------------------------

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    # ------------------------------------------------------
    # SAVE FULL RESULTS
    # ------------------------------------------------------

    full_path = os.path.join(

        TUNING_DIR,

        f"tuning_results_{timestamp}.csv"
    )

    out_df.to_csv(

        full_path,

        index=False
    )

    print(
        f"[Tuning] Saved full results:"
        f" {full_path}"
    )

    # ------------------------------------------------------
    # TOP CONFIGS
    # ------------------------------------------------------

    topk = out_df.head(10)

    top_path = os.path.join(

        TUNING_DIR,

        f"top_configs_{timestamp}.csv"
    )

    topk.to_csv(

        top_path,

        index=False
    )

    print(
        f"[Tuning] Saved top configs:"
        f" {top_path}"
    )

    # ------------------------------------------------------
    # BEST CONFIG
    # ------------------------------------------------------

    best = out_df.iloc[0]

    print(
        "\n========== "
        "BEST CONFIG "
        "==========\n"
    )

    cols = [

        "alpha",
        "beta",
        "tau",
        "mu",
        "eta",

        "system_score",

        "f1",
        "f1_std",

        "cue",
        "ruae",
        "mud",
        "ugt",
        "aue",
        "ecg",

        "compression_ratio",

        "entropy",

        "adaptive_budget",

        "used_tokens"
    ]

    for col in cols:

        if col in best:

            print(
                f"{col}: "
                f"{best[col]}"
            )

    # ------------------------------------------------------
    # SAVE BEST JSON
    # ------------------------------------------------------

    json_path = os.path.join(

        TUNING_DIR,

        f"best_config_{timestamp}.json"
    )

    save_json(
        best.to_dict(),
        json_path
    )

    print(
        f"\n[Tuning] Saved best config:"
        f" {json_path}"
    )

    return out_df

# ==========================================================
# QUICK SUMMARY
# ==========================================================

def quick_tuning_summary():

    df = load_results()

    df = filter_uaba(df)

    grouped = df.groupby(
        "method"
    ).mean(numeric_only=True)

    print(
        "\n========== "
        "QUICK SUMMARY "
        "==========\n"
    )

    cols = [

        "f1",

        "cue",

        "ruae",

        "mud",

        "ugt",

        "aue",

        "ecg",

        "compression_ratio",

        "entropy",

        "adaptive_budget",

        "used_tokens"
    ]

    cols = [

        c for c in cols

        if c in grouped.columns
    ]

    print(
        grouped[cols]
    )

# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    run_tuning()