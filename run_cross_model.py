import os
import gc
import time
import random
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

# Workaround for pyarrow crash in sentence_transformers
try:
    import pyarrow
    import datasets
except ImportError:
    pass

import config
import generator
import data_pipeline
from run_experiment import run_example, set_all_seeds

# Set seed for reproducibility
SEED = 42

def select_subset(data_test):
    # Select first 50 rows for each of the 5 datasets: nq, triviaqa, hotpotqa, asqa, 2wiki
    target_datasets = ["nq", "triviaqa", "hotpotqa", "asqa", "2wiki"]
    counts = {ds: 0 for ds in target_datasets}
    subset = []
    
    for row in data_test:
        ds = row["dataset"]
        if ds in counts and counts[ds] < 50:
            subset.append(row)
            counts[ds] += 1
            
    print("\n[Subset Selection] Selected queries count per dataset:")
    for ds, count in counts.items():
        print(f"  {ds}: {count}")
    print(f"Total subset queries: {len(subset)}")
    return subset

def evaluate_calibration(df, model_label):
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
    except Exception as e:
        auroc = np.nan
        
    bins = np.linspace(0, 1.0, 11)
    ece = 0.0
    total = len(retrieval_certainty)
    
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
            
    f1_mean = df[df["method"] == "UABA"]["f1"].mean()
    f1_topk = df[df["method"] == "TopK"]["f1"].mean()
    f1_gain = f1_mean - f1_topk
    
    tokens_mean = df[df["method"] == "UABA"]["used_tokens"].mean()
    tokens_topk = df[df["method"] == "TopK"]["used_tokens"].mean()
    
    stats = {
        "model": model_label,
        "UABA_F1": f1_mean,
        "TopK_F1": f1_topk,
        "F1_Gain": f1_gain,
        "UABA_Tokens": tokens_mean,
        "TopK_Tokens": tokens_topk,
        "ECE": ece,
        "AUROC": auroc,
        "Brier_Score": brier
    }
    return stats

def main():
    print("========== UABA CROSS-MODEL GENERALIZATION SWEEP ==========")
    
    # Load all data
    data = data_pipeline.load_all()
    test_rows = data["test"]
    subset = select_subset(test_rows)
    
    # Define models to run
    models_to_test = [
        {"name": "Qwen/Qwen2.5-0.5B-Instruct", "label": "Qwen2.5-0.5B-Instruct", "filename": "qwen_0.5b"},
        {"name": "Qwen/Qwen2.5-3B-Instruct", "label": "Qwen2.5-3B-Instruct", "filename": "qwen_3b"}
    ]
    
    summary_stats = []
    
    for m in models_to_test:
        model_name = m["name"]
        model_label = m["label"]
        filename = m["filename"]
        
        print(f"\n==================================================")
        print(f"TESTING MODEL: {model_label} ({model_name})")
        print(f"==================================================")
        
        # Test loading the model first
        try:
            print(f"Pre-loading tokenizer and model: {model_name}...")
            generator.load_llm(model_name)
        except Exception as e:
            print(f"Failed to load model {model_name}: {e}")
            if "fallback" in m:
                fallback_name = m["fallback"]
                print(f"Attempting fallback to open-access model: {fallback_name}...")
                model_name = fallback_name
                model_label = f"{model_label} (Fallback: Phi-3.5-mini)"
                try:
                    generator.load_llm(model_name)
                except Exception as e_fallback:
                    print(f"Fallback model also failed to load: {e_fallback}")
                    continue
            else:
                continue
                
        # Override DEFAULT_MODEL inside generator
        generator.DEFAULT_MODEL = model_name
        
        records = []
        
        # We run TopK and UABA on budgets 128 and 256
        methods = ["TopK", "UABA"]
        budgets = [128, 256]
        seed = 42
        
        # Run loop
        total_steps = len(subset) * len(budgets) * len(methods)
        progress = tqdm(total=total_steps, desc=f"Evaluating {model_label}")
        
        for idx, row in enumerate(subset):
            for budget in budgets:
                for method in methods:
                    try:
                        example_seed = seed * 10000 + idx
                        set_all_seeds(example_seed)
                        
                        row_with_seed = dict(row)
                        row_with_seed["_run_seed"] = seed * 100 + idx
                        
                        rec = run_example(
                            row=row_with_seed,
                            base_budget=budget,
                            method_name=method,
                            abstention_threshold=1.1
                        )
                        rec["seed"] = seed
                        records.append(rec)
                    except Exception as ex:
                        print(f"Error evaluating query {idx} on {method}: {ex}")
                    progress.update(1)
                    
        progress.close()
        
        # Save DataFrame
        df = pd.DataFrame(records)
        results_path = f"results/uaba_results_cross_{filename}.csv"
        df.to_csv(results_path, index=False)
        print(f"Saved results to {results_path}")
        
        # Compute calibration and QA performance stats
        stats = evaluate_calibration(df, model_label)
        if stats:
            summary_stats.append(stats)
            print("\nEvaluation Stats:")
            for k, v in stats.items():
                print(f"  {k}: {v}")
                
        # Free memory
        generator._tokenizer = None
        generator._model = None
        generator._model_name = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
    # Write summary report
    if summary_stats:
        summary_df = pd.DataFrame(summary_stats)
        summary_path = "analysis/cross_model_generalization.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"\nSaved cross-model summary report to {summary_path}")
        print(summary_df)

if __name__ == "__main__":
    main()
