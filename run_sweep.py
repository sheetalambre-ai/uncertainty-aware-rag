import os
import itertools
import pandas as pd
import numpy as np

# Workaround for pyarrow crash in sentence_transformers
try:
    import pyarrow
    import datasets
except ImportError:
    pass

import config
import run_experiment

def main():
    # Save original settings
    orig_methods = config.METHODS
    orig_max_examples = config.MAX_EXAMPLES
    orig_seeds = config.RUN_SEEDS
    orig_eval_split = getattr(config, "EVAL_SPLIT", "test")
    
    # Configure for fast hyperparameter sweep
    # We only sweep UABA parameters, no need to rerun baselines.
    config.METHODS = ["UABA"]
    config.MAX_EXAMPLES = 25  # Fast representative subset for dev split tuning
    config.RUN_SEEDS = [42, 123]  # Keep 2 seeds for stability
    config.EVAL_SPLIT = "dev"
    
    # Patch run_experiment namespace variables directly
    run_experiment.METHODS = ["UABA"]
    run_experiment.MAX_EXAMPLES = 25
    run_experiment.RUN_SEEDS = [42, 123]
    
    # Grid search space (8 combinations)
    grid = {
        "alpha": [0.2, 0.5],
        "beta": [0.2, 0.5],
        "eta": [0.05, 0.2]
    }
    
    keys = list(grid.keys())
    values = [grid[k] for k in keys]
    combos = list(itertools.product(*values))
    
    print(f"Starting sweep of {len(combos)} UABA hyperparameter configurations on the DEV split...")
    
    all_dfs = []
    
    for idx, combo in enumerate(combos):
        params = dict(zip(keys, combo))
        print(f"\n==================================================")
        print(f"Sweep Config {idx+1}/{len(combos)}: {params}")
        print(f"==================================================")
        
        # Patch config module
        config.UABA_ALPHA = params["alpha"]
        config.UABA_BETA = params["beta"]
        config.UABA_ETA = params["eta"]
        
        # Force active config variables to update
        config.METHODS = ["UABA"]
        config.MAX_EXAMPLES = 25
        config.EVAL_SPLIT = "dev"
        run_experiment.METHODS = ["UABA"]
        run_experiment.MAX_EXAMPLES = 25
        
        # Run experiment for this config
        try:
            df = run_experiment.run_experiment()
            all_dfs.append(df)
        except Exception as e:
            print(f"Error running config {params}: {e}")
            
    # Restore original config settings
    config.METHODS = orig_methods
    config.MAX_EXAMPLES = orig_max_examples
    config.RUN_SEEDS = orig_seeds
    config.EVAL_SPLIT = orig_eval_split
    run_experiment.METHODS = orig_methods
    run_experiment.MAX_EXAMPLES = orig_max_examples
    run_experiment.RUN_SEEDS = orig_seeds
    
    if not all_dfs:
        print("No successful runs in sweep.")
        return
        
    # Combine all sweep results
    sweep_df = pd.concat(all_dfs, ignore_index=True)
    
    # Save combined sweep results to a dedicated file
    sweep_results_path = os.path.join(config.RESULTS_DIR, "uaba_sweep_results.csv")
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    sweep_df.to_csv(sweep_results_path, index=False)
    print(f"Saved all sweep results to {sweep_results_path}")

if __name__ == "__main__":
    main()
