import os
import pandas as pd

def merge_results():
    backup_path = os.path.join("results", "uaba_results_backup.csv")
    new_path = os.path.join("results", "uaba_results.csv")
    
    if not os.path.exists(backup_path):
        print(f"[Error] Backup file not found at {backup_path}!")
        return
        
    if not os.path.exists(new_path):
        print(f"[Error] New results file not found at {new_path}!")
        return
        
    print("[Merge] Loading backup results...")
    backup_df = pd.read_csv(backup_path)
    
    print("[Merge] Loading new results...")
    new_df = pd.read_csv(new_path)
    
    # Baselines that do not depend on the uncertainty estimator
    baseline_methods = [
        "TopK",
        "Greedy",
        "MMR",
        "Coverage",
        "SelectiveContext",
        "DETR",
        "CAR",
        "UABA-NoUncertainty"
    ]
    
    # Filter out baselines from backup
    backup_baselines = backup_df[backup_df["method"].isin(baseline_methods)].copy()
    
    # Identify which methods were newly run
    new_methods = new_df["method"].unique().tolist()
    print(f"[Merge] Baseline methods from backup: {baseline_methods} ({len(backup_baselines)} rows)")
    print(f"[Merge] New methods from recent run: {new_methods} ({len(new_df)} rows)")
    
    # Concatenate
    combined_df = pd.concat([backup_baselines, new_df], ignore_index=True)
    
    # Save back to results/uaba_results.csv
    combined_df.to_csv(new_path, index=False)
    print(f"[Merge] Successfully saved combined results to {new_path} ({len(combined_df)} rows total).")

if __name__ == "__main__":
    merge_results()
