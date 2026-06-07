import os
import sys
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm

# Ensure parent directory is in path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_pipeline import load_all
from run_experiment import run_example, set_all_seeds
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def train_estimator():
    print("[Train] Loading dev dataset...")
    data = load_all()
    dev_rows = data["dev"]
    print(f"[Train] Loaded {len(dev_rows)} dev examples.")
    
    seeds = [42, 123]
    budgets = [128, 256]
    methods = ["UABA", "TopK"]
    
    records = []
    print("[Train] Executing dev runs to collect feature data...")
    for seed in seeds:
        for budget in budgets:
            for method in methods:
                for idx, row in enumerate(tqdm(dev_rows, desc=f"Seed {seed} | Budget {budget} | {method}")):
                    set_all_seeds(seed * 10000 + idx)
                    row_with_seed = dict(row)
                    row_with_seed["_run_seed"] = seed * 100 + idx
                    
                    try:
                        rec = run_example(
                            row=row_with_seed,
                            base_budget=budget,
                            method_name=method,
                            abstention_threshold=1.1
                        )
                        records.append(rec)
                    except Exception as e:
                        print(f"Error running example {idx}: {e}")
                        
    df = pd.DataFrame(records)
    print(f"[Train] Collected {len(df)} samples.")
    
    # Feature columns
    feature_names = [
        "retrieval_entropy",
        "retrieval_margin",
        "retrieval_coverage",
        "gini_coefficient",
        "rank_weighted_entropy",
        "emb_consistency",
        "sparse_dense_consistency",
        "score_sharpness_std",
        "score_sharpness_coef",
        "num_candidates",
        "base_budget"
    ]
    
    X = df[feature_names].values
    
    # Label is error = 1.0 - correctness
    correctness = (df["f1"] >= 0.5).astype(float).values
    y = (1.0 - correctness).astype(int)
    
    print(f"[Train] Failure rate on dev: {np.mean(y):.4f}")
    
    # Fit scaler and model
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Simple logistic regression with L2 regularization
    model = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    model.fit(X_scaled, y)
    
    # Evaluate train accuracy and ROC AUC
    train_probs = model.predict_proba(X_scaled)[:, 1]
    from sklearn.metrics import roc_auc_score
    try:
        train_auc = roc_auc_score(y, train_probs)
        print(f"[Train] Train ROC AUC: {train_auc:.4f}")
    except Exception as e:
        print(f"[Train] Could not compute ROC AUC: {e}")
        
    # Save the model
    os.makedirs("checkpoints", exist_ok=True)
    model_path = os.path.join("checkpoints", "uncertainty_model.pkl")
    model_data = {
        "model": model,
        "scaler": scaler,
        "feature_names": feature_names
    }
    
    with open(model_path, "wb") as f:
        pickle.dump(model_data, f)
        
    print(f"[Train] Successfully saved uncertainty model to {model_path}")

if __name__ == "__main__":
    train_estimator()
