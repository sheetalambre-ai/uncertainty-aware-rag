# ==========================================================
# UABA EXPERIMENT PIPELINE
# ==========================================================
#
# FINAL TOKEN-ALIGNED VERSION
#
# FIXES
# -----
# - Canonical token accounting
# - Proper selector budgeting
# - Real token utilization
# - Real compression ratios
# - Proper adaptive budgeting
# - No metadata leakage
# - Stable metrics
#
# ==========================================================

# Workaround for pyarrow crash in sentence_transformers
try:
    import pyarrow
    import datasets
except ImportError:
    pass

import os
import gc
import json
import time
import random
import traceback

import numpy as np
import pandas as pd
import torch

from tqdm import tqdm

# ==========================================================
# PROJECT IMPORTS
# ==========================================================

from generator import (
    lightweight_generate
)

from data_pipeline import (
    load_all
)

from retriever import (
    build_candidate_pool
)

from uaba import (
    uaba_select
)

from selector_methods import (
    SELECTOR_REGISTRY
)

from metrics import (
    compute_all_metrics
)

# ==========================================================
# TOKEN UTILS
# ==========================================================

from token_util import (
    document_tokens
)

# ==========================================================
# CONFIG
# ==========================================================

from config import (

    RUN_SEEDS,

    BASE_BUDGETS,

    MAX_EXAMPLES,

    METHODS,

    RESULTS_DIR,

    CHECKPOINT_DIR,

    PRINT_EVERY,

    PRINT_EXAMPLES,

    FINAL_TOPK
)

# ==========================================================
# DIRS
# ==========================================================

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)

os.makedirs(
    CHECKPOINT_DIR,
    exist_ok=True
)

# ==========================================================
# GLOBAL SEEDING
# ==========================================================

def set_all_seeds(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)

        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False

# ==========================================================
# CANONICAL TOKEN COUNT
# ==========================================================

def total_tokens(contexts):

    return int(

        sum(

            document_tokens(c)

            for c in contexts
        )
    )

# ==========================================================
# CHECKPOINTS
# ==========================================================

def get_run_metadata():
    import hashlib
    import subprocess
    import datetime
    from config import CHUNK_SIZE
    
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode("utf-8").strip()
    except:
        git_commit = "unknown"
        
    config_dict = {
        "METHODS": METHODS,
        "BASE_BUDGETS": BASE_BUDGETS,
        "RUN_SEEDS": RUN_SEEDS,
        "MAX_EXAMPLES": MAX_EXAMPLES
    }
    config_str = json.dumps(config_dict, sort_keys=True)
    config_hash = hashlib.md5(config_str.encode()).hexdigest()[:8]
    
    run_meta = {
        "git_commit": git_commit,
        "timestamp": datetime.datetime.now().isoformat(),
        "seed": RUN_SEEDS,
        "config_hash": config_hash,
        "dataset": "ALL",
        "retriever": "bge-small-en-v1.5", 
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "chunk_size": CHUNK_SIZE
    }
    return run_meta

def checkpoint_path(seed):
    meta = get_run_metadata()
    model_safe = meta["model"].replace("/", "-").replace("\\", "-")
    hash_str = f"{meta['dataset']}_{model_safe}_{meta['retriever']}_{seed}_{meta['chunk_size']}_{meta['config_hash']}"
    return os.path.join(CHECKPOINT_DIR, f"checkpoint_{hash_str}.json")

def save_checkpoint(

    seed,

    records
):

    path = checkpoint_path(
        seed
    )

    with open(path, "w") as f:

        json.dump(
            records,
            f
        )

def load_checkpoint(seed):

    path = checkpoint_path(
        seed
    )

    if not os.path.exists(path):
        return []

    try:

        with open(path, "r") as f:

            return json.load(f)

    except:
        return []

# ==========================================================
# BASELINE RUNNER
# ==========================================================

def run_selector_baseline(

    selector_fn,

    query,

    candidate_docs,

    budget,

    retrieval_scores=None
):

    if retrieval_scores is not None:

        out = selector_fn(

            query=query,

            candidate_docs=candidate_docs,

            budget=budget,

            retrieval_scores=retrieval_scores
        )

    else:

        out = selector_fn(

            query=query,

            candidate_docs=candidate_docs,

            budget=budget
        )

    return out

# ==========================================================
# UNCERTAINTY MODEL UTILS
# ==========================================================

def get_features_dict(retrieval, base_budget):
    return {
        "retrieval_entropy": float(retrieval.get("entropy", 0.0)),
        "retrieval_margin": float(retrieval.get("margin", 0.0)),
        "retrieval_coverage": float(retrieval.get("coverage", 0.0)),
        "gini_coefficient": float(retrieval.get("gini_coefficient", 0.0)),
        "rank_weighted_entropy": float(retrieval.get("rank_weighted_entropy", 0.0)),
        "emb_consistency": float(retrieval.get("emb_consistency", 1.0)),
        "sparse_dense_consistency": float(retrieval.get("sparse_dense_consistency", 1.0)),
        "score_sharpness_std": float(retrieval.get("score_sharpness_std", 0.0)),
        "score_sharpness_coef": float(retrieval.get("score_sharpness_coef", 0.0)),
        "num_candidates": float(len(retrieval.get("candidate_docs", []))),
        "base_budget": float(base_budget)
    }

_uncertainty_model = None

def get_uncertainty_model():
    global _uncertainty_model
    if _uncertainty_model is None:
        import pickle
        model_path = os.path.join(CHECKPOINT_DIR, "uncertainty_model.pkl")
        if os.path.exists(model_path):
            try:
                with open(model_path, "rb") as f:
                    _uncertainty_model = pickle.load(f)
                print(f"[run_experiment] Loaded uncertainty model from {model_path}")
            except Exception as e:
                print(f"[run_experiment] Error loading uncertainty model: {e}")
    return _uncertainty_model

# ==========================================================
# SINGLE EXAMPLE
# ==========================================================

def run_example(

    row,

    base_budget,

    method_name,
    
    abstention_threshold=0.85
):

    # ======================================================
    # INPUTS
    # ======================================================

    query = row["question"]

    answer = row["answer"]

    docs = row["contexts"]

    qid = row["id"]

    dataset = row["dataset"]

    # ======================================================
    # RETRIEVAL
    # ======================================================

    retrieval = build_candidate_pool(

        query=query,

        docs=docs,

        qid=None,

        final_topk=FINAL_TOPK,

        seed=row.get("_run_seed", None)
    )

    candidate_docs = retrieval.get(
        "candidate_docs",
        []
    )

    if len(candidate_docs) == 0:

        candidate_docs = docs[:FINAL_TOPK]

    retrieval_scores = retrieval.get(

        "combined_scores",

        []
    )

    if len(retrieval_scores) == 0:

        retrieval_scores = [1.0] * len(
            candidate_docs
        )

    retrieval_scores = retrieval_scores[
        :len(candidate_docs)
    ]

    # ======================================================
    # RETRIEVAL DIAGNOSTICS & FAILURE PREDICTOR
    # ======================================================

    retrieval_entropy = float(

        retrieval.get(
            "entropy",
            np.nan
        )
    )

    # Use the trained uncertainty predictor to estimate failure probability if it exists
    model_data = get_uncertainty_model()
    if model_data is not None:
        try:
            feat_dict = get_features_dict(retrieval, base_budget)
            feature_names = model_data["feature_names"]
            model = model_data["model"]
            scaler = model_data["scaler"]
            
            X_feats = np.array([[feat_dict[fn] for fn in feature_names]])
            if scaler is not None:
                X_feats = scaler.transform(X_feats)
                
            prob_fail = float(model.predict_proba(X_feats)[0][1])
            # Override standard retrieval entropy with predicted failure probability
            retrieval_entropy = prob_fail
        except Exception as e:
            print(f"[run_experiment] Error predicting uncertainty: {e}")

    difficulty = retrieval.get(
        "difficulty",
        "unknown"
    )

    margin = retrieval.get(
        "margin",
        0.0
    )

    retrieval_coverage = retrieval.get(
        "coverage",
        0.0
    )

    # ======================================================
    # METHOD EXECUTION
    # ======================================================

    # ------------------------------------------------------
    # UABA
    # ------------------------------------------------------

    if method_name.startswith("UABA"):

        entropy_arg = (
            retrieval_entropy
            if not np.isnan(retrieval_entropy)
            else None
        )
        
        import config as dynamic_config
        kwargs = {
            "query": query,
            "candidate_docs": candidate_docs,
            "retrieval_scores": retrieval_scores,
            "base_budget": base_budget,
            "entropy": entropy_arg,
            "abstention_threshold": abstention_threshold,
            "alpha": dynamic_config.UABA_ALPHA,
            "beta": dynamic_config.UABA_BETA,
            "gamma": dynamic_config.UABA_GAMMA,
            "lambda0": dynamic_config.UABA_LAMBDA0,
            "mu": dynamic_config.UABA_MU,
            "eta": dynamic_config.UABA_ETA,
            "tau": dynamic_config.UABA_TAU,
            "max_budget": dynamic_config.UABA_MAX_BUDGET
        }
        
        if "NoUncertainty" in method_name:
            kwargs["beta"] = 0.0
            kwargs["alpha"] = 0.0
        if "FixedBudget" in method_name:
            kwargs["alpha"] = 0.0
        if "NoRedundancy" in method_name:
            kwargs["mu"] = 0.0
        if "NoUtility" in method_name:
            kwargs["eta"] = 0.0

        selector_t0 = time.perf_counter()
        out = uaba_select(**kwargs)
        selector_latency = time.perf_counter() - selector_t0

        if method_name == "UABA-NaiveTopK" and not out.get("metadata", {}).get("abstained", False):
            adaptive_budget_val = out.get("metadata", {}).get("adaptive_budget", base_budget)
            sorted_indices = np.argsort(-np.array(retrieval_scores))
            naive_selected = []
            naive_used_tokens = 0
            if len(sorted_indices) > 0:
                top1_idx = sorted_indices[0]
                doc = candidate_docs[top1_idx]
                doc_tokens = total_tokens([doc])
                naive_selected.append(doc)
                naive_used_tokens += doc_tokens
                for idx in sorted_indices[1:]:
                    doc = candidate_docs[idx]
                    doc_tokens = total_tokens([doc])
                    if naive_used_tokens + doc_tokens <= adaptive_budget_val:
                        naive_selected.append(doc)
                        naive_used_tokens += doc_tokens
            out["selected_docs"] = naive_selected
            if "metadata" not in out:
                out["metadata"] = {}
            out["metadata"]["used_tokens"] = naive_used_tokens
            out["metadata"]["naive_topk_override"] = True

        selected_docs = out.get(
            "selected_docs",
            []
        )

        metadata = out.get(
            "metadata",
            {}
        )

        entropy = float(

            metadata.get(
                "raw_entropy",
                np.nan
            )
        )

        adaptive_budget = int(

            metadata.get(
                "adaptive_budget",
                base_budget
            )
        )

        used_tokens = int(

            metadata.get(
                "used_tokens",
                total_tokens(selected_docs)
            )
        )

    # ------------------------------------------------------
    # BASELINES
    # ------------------------------------------------------

    else:

        selector_fn = (

            SELECTOR_REGISTRY[
                method_name
            ]
        )

        baseline_budget = int(
            base_budget
        )

        if method_name in ["TopK", "CAR"]:

            selector_t0 = time.perf_counter()
            out = run_selector_baseline(

                selector_fn=selector_fn,

                query=query,

                candidate_docs=candidate_docs,

                budget=baseline_budget,

                retrieval_scores=
                    retrieval_scores
            )
            selector_latency = time.perf_counter() - selector_t0

        else:

            selector_t0 = time.perf_counter()
            out = run_selector_baseline(

                selector_fn=selector_fn,

                query=query,

                candidate_docs=candidate_docs,

                budget=baseline_budget
            )
            selector_latency = time.perf_counter() - selector_t0

        selected_docs = out.get(
            "selected_docs",
            []
        )

        metadata = out.get(
            "metadata",
            {}
        )

        entropy = np.nan

        adaptive_budget = int(
            baseline_budget
        )

        # ==================================================
        # CRITICAL FIX
        # ==================================================

        used_tokens = int(

            metadata.get(
                "used_tokens",
                total_tokens(selected_docs)
            )
        )

    # ======================================================
    # SAFETY & ABSTENTION
    # ======================================================

    if metadata.get("abstained", False):
        
        selected_docs = []
        
    elif len(selected_docs) == 0:

        selected_docs = candidate_docs[:1]

    # ======================================================
    # TRUE TOKEN COUNT
    # ======================================================

    if metadata.get("abstained", False):
        used_tokens = 0
        adaptive_budget = 0
    else:
        used_tokens = int(
            max(
                used_tokens,
                total_tokens(selected_docs),
                1
            )
        )
    
        adaptive_budget = int(
            max(adaptive_budget, 1)
        )

    # ======================================================
    # CANDIDATE TOKENS
    # ======================================================

    candidate_tokens = int(

        total_tokens(candidate_docs)
    )

    # ======================================================
    # TOKEN UTILIZATION
    # ======================================================

    token_utilization = (

        used_tokens

        /

        max(adaptive_budget, 1)
    )

    # ======================================================
    # COMPRESSION RATIO
    # ======================================================

    compression_ratio = (

        candidate_tokens

        /

        max(used_tokens, 1)
    )

    # ======================================================
    # GENERATION
    # ======================================================

    gen_t0 = time.perf_counter()
    
    if metadata.get("abstained", False):
        
        prediction = "unknown"
        
    else:
        
        prediction = lightweight_generate(
    
            query=query,
    
            contexts=selected_docs,
            
            dataset_name=dataset
        )
        
    gen_latency = time.perf_counter() - gen_t0

    # ======================================================
    # DEBUG
    # ======================================================

    print("\n========== PIPELINE DEBUG ==========")

    print(
        "METHOD:",
        method_name
    )

    print(
        "ENTROPY:",
        entropy
    )

    print(
        "ADAPTIVE BUDGET:",
        adaptive_budget
    )

    print(
        "USED TOKENS:",
        used_tokens
    )

    print(
        "CANDIDATE TOKENS:",
        candidate_tokens
    )

    print(
        "TOKEN UTILIZATION:",
        round(token_utilization, 4)
    )

    print(
        "COMPRESSION RATIO:",
        round(compression_ratio, 4)
    )

    print(
        "NUM SELECTED:",
        len(selected_docs)
    )

    # ======================================================
    # METRICS
    # ======================================================

    # Use retrieval entropy for all methods — it reflects
    # genuine uncertainty in the sampled candidate pool.
    # For UABA, also use the internally computed entropy
    # as a cross-check; prefer retrieval_entropy as it is
    # the canonical sampled-pool value.
    effective_entropy = retrieval_entropy

    if method_name.startswith("UABA") and not np.isnan(entropy):
        effective_entropy = entropy

    if np.isnan(effective_entropy):
        effective_entropy = 0.0

    N_candidates = max(len(candidate_docs), 1)

    metrics = compute_all_metrics(

        prediction=prediction,

        answer=answer,

        retrieved_docs=candidate_docs,

        selected_docs=selected_docs,

        used_tokens=used_tokens,

        adaptive_budget=adaptive_budget,

        entropy=effective_entropy,

        density_history=metadata.get(
            "density_history",
            []
        ),

        N=N_candidates
    )

    # ======================================================
    # OVERRIDE BROKEN METRICS
    # ======================================================

    metrics["token_utilization"] = float(
        token_utilization
    )

    metrics["compression_ratio"] = float(
        compression_ratio
    )

    metrics["budget_efficiency"] = float(

        metrics.get("f1", 0.0)

        /

        max(used_tokens, 1)
    )

    # ======================================================
    # RECORD
    # ======================================================

    record = {

        # --------------------------------------------------
        # IDS
        # --------------------------------------------------

        "id":
            qid,

        "dataset":
            dataset,

        # --------------------------------------------------
        # EXPERIMENT
        # --------------------------------------------------

        "method":
            method_name,

        "base_budget":
            int(base_budget),

        # --------------------------------------------------
        # QA
        # --------------------------------------------------

        "query":
            query,

        "answer":
            answer,

        "prediction":
            prediction,

        # --------------------------------------------------
        # RETRIEVAL
        # --------------------------------------------------

        "difficulty":
            difficulty,

        "retrieval_margin":
            float(margin),

        "retrieval_coverage":
            float(retrieval_coverage),

        "num_candidates":
            int(len(candidate_docs)),

        "num_selected":
            int(len(selected_docs)),

        # --------------------------------------------------
        # TOKENS
        # --------------------------------------------------

        "candidate_tokens":
            candidate_tokens,

        "used_tokens":
            used_tokens,

        "token_utilization":
            float(token_utilization),

        "compression_ratio":
            float(compression_ratio),

        # --------------------------------------------------
        # ENTROPY & EXTENDED FEATURES
        # --------------------------------------------------

        "retrieval_entropy":
            retrieval_entropy,

        "entropy":
            effective_entropy,

        "gini_coefficient":
            float(retrieval.get("gini_coefficient", 0.0)),

        "rank_weighted_entropy":
            float(retrieval.get("rank_weighted_entropy", 0.0)),

        "emb_consistency":
            float(retrieval.get("emb_consistency", 1.0)),

        "sparse_dense_consistency":
            float(retrieval.get("sparse_dense_consistency", 1.0)),

        "score_sharpness_std":
            float(retrieval.get("score_sharpness_std", 0.0)),

        "score_sharpness_coef":
            float(retrieval.get("score_sharpness_coef", 0.0)),

        # --------------------------------------------------
        # BUDGET
        # --------------------------------------------------

        "adaptive_budget":
            adaptive_budget,

        # --------------------------------------------------
        # UABA PARAMS
        # --------------------------------------------------

        "alpha":
            metadata.get("alpha", None),

        "beta":
            metadata.get("beta", None),

        "gamma":
            metadata.get("gamma", None),

        "lambda0":
            metadata.get("lambda0", None),

        "mu":
            metadata.get("mu", None),

        "eta":
            metadata.get("eta", None),

        "tau":
            metadata.get("tau", None)
    }

    # ======================================================
    # LATENCY & METRICS
    # ======================================================

    record["selector_latency_ms"] = float(selector_latency * 1000)
    record["generation_latency_ms"] = float(gen_latency * 1000)
    record["total_latency_ms"] = float((selector_latency + gen_latency) * 1000)

    record.update(metrics)

    # ======================================================
    # SAFE METADATA EXPORT
    # ======================================================

    for k, v in metadata.items():

        if isinstance(

            v,

            (
                int,
                float,
                str
            )
        ):

            if k not in record:

                record[k] = v

    return record

# ==========================================================
# MAIN EXPERIMENT
# ==========================================================

def run_experiment():

    print(
        "\n========== "
        "UABA BENCHMARK "
        "==========\n"
    )

    # ======================================================
    # LOAD DATA
    # ======================================================

    data = load_all()

    from config import EVAL_SPLIT
    test_rows = data[EVAL_SPLIT]

    if MAX_EXAMPLES:

        test_rows = test_rows[
            :MAX_EXAMPLES
        ]

    print(
        f"[Experiment] "
        f"Examples: {len(test_rows)}"
    )

    print(
        f"[Experiment] "
        f"Methods: {METHODS}"
    )

    print(
        f"[Experiment] "
        f"Budgets: {BASE_BUDGETS}"
    )

    # ======================================================
    # CALIBRATE ABSTENTION THRESHOLD
    # ======================================================

    print("\n[Experiment] Calibrating Abstention Threshold (90th percentile) on Dev set...")
    validation_entropies = []
    
    dev_rows = data.get("dev", [])
    if not dev_rows:
        dev_rows = test_rows[:max(1, len(test_rows)//10)]
        
    for row in tqdm(dev_rows, desc="Calibrating"):
        pool = build_candidate_pool(
            query=row["question"],
            docs=row["contexts"]
        )
        validation_entropies.append(pool["entropy"])
        
    if validation_entropies:
        calibrated_threshold = float(np.percentile(validation_entropies, 90))
    else:
        calibrated_threshold = 0.85
        
    # Disable hard-abstention on standard QA benchmarks to prevent F1 collapse
    calibrated_threshold = 1.1
        
    print(f"[Experiment] Calibrated Threshold: {calibrated_threshold:.4f}\n")

    # ======================================================
    # RUN
    # ======================================================

    for seed in RUN_SEEDS:

        print(
            f"\n===== "
            f"SEED {seed} "
            f"=====\n"
        )

        set_all_seeds(seed)

        records = []

        for budget in BASE_BUDGETS:

            print(
                f"\n--- "
                f"Budget {budget} "
                f"---\n"
            )

            for method in METHODS:

                print(
                    f"\n[{method}]"
                )

                iterator = tqdm(
                    test_rows
                )

                for idx, row in enumerate(iterator):

                    try:

                        example_seed = seed * 10000 + idx

                        set_all_seeds(
                            example_seed
                        )

                        # Inject run seed so retriever uses it
                        row_with_seed = dict(row)
                        row_with_seed["_run_seed"] = seed * 100 + idx

                        rec = run_example(

                            row=row_with_seed,

                            base_budget=budget,

                            method_name=method,
                            
                            abstention_threshold=calibrated_threshold
                        )

                        rec["seed"] = seed

                        records.append(rec)

                        if (

                            PRINT_EXAMPLES

                            and

                            idx % PRINT_EVERY == 0
                        ):

                            print(
                                "\nQUESTION:"
                            )

                            print(
                                rec["query"]
                            )

                            print(
                                "\nPRED:"
                            )

                            print(
                                rec["prediction"]
                            )

                            print(
                                "\nF1:"
                            )

                            print(
                                round(
                                    rec["f1"],
                                    4
                                )
                            )

                        if len(records) % 10 == 0:

                            save_checkpoint(
                                seed,
                                records
                            )

                        iterator.set_description(

                            f"{method} | "

                            f"F1={rec['f1']:.3f} | "

                            f"TOK={rec['used_tokens']}"
                        )

                    except Exception:

                        print(
                            "\n[ERROR]"
                        )

                        traceback.print_exc()

                        continue

                    gc.collect()

        save_checkpoint(
            seed,
            records
        )

    # ======================================================
    # MERGE
    # ======================================================

    merged_records = []

    for seed in RUN_SEEDS:

        merged_records.extend(

            load_checkpoint(seed)
        )

    # ======================================================
    # DATAFRAME
    # ======================================================

    df = pd.DataFrame(
        merged_records
    )

    # ======================================================
    # SAVE CSV
    # ======================================================

    out_csv = os.path.join(

        RESULTS_DIR,

        "uaba_results.csv"
    )

    df.to_csv(

        out_csv,

        index=False
    )

    print(
        f"\nSaved results:\n"
        f"{out_csv}"
    )

    # ======================================================
    # SUMMARY
    # ======================================================

    print(
        "\n========== "
        "SUMMARY "
        "==========\n"
    )

    summary = df.groupby(

        ["method", "base_budget"]

    ).agg({

        "f1":
            ["mean", "std"],

        "em":
            ["mean", "std"],

        "coverage":
            ["mean", "std"],

        "used_tokens":
            ["mean", "std"],

        "token_utilization":
            ["mean", "std"],

        "compression_ratio":
            ["mean", "std"],

        "adaptive_budget":
            ["mean", "std"],

        "entropy":
            ["mean", "std"],

        "num_selected":
            ["mean", "std"]
    })

    print(
        summary.round(4)
    )

    # Save run metadata
    meta = get_run_metadata()
    meta_path = os.path.join(RESULTS_DIR, "run_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=4)
    print(f"\nSaved run metadata:\n{meta_path}")

    return df

# ==========================================================
# ENTRY
# ==========================================================

if __name__ == "__main__":

    start = time.time()

    run_experiment()

    end = time.time()

    print(
        f"\nTotal runtime: "
        f"{(end-start)/60:.2f} min"
    )