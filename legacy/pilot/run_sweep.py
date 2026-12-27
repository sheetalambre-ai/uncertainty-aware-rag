"""Multi-seed reproducibility wrapper for `run_nested_benchmark.py` (no runtime config patching)."""

from __future__ import annotations

import argparse

from run_nested_benchmark import run_nested_experiment


def main() -> None:
    p = argparse.ArgumentParser(description="Run nested benchmark across multiple seeds cleanly")
    p.add_argument("--model", type=str, default="google/flan-t5-base")
    p.add_argument("--n-per-dataset", type=int, default=30)
    p.add_argument("--depths", type=int, nargs="+", default=[1, 2, 4, 6])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    p.add_argument("--skip-minicheck", action="store_true")
    args = p.parse_args()

    for seed in args.seeds:
        print(f"\n=== Seed {seed} ===")
        run_nested_experiment(
            model_name=args.model,
            n_per_dataset=args.n_per_dataset,
            depths=args.depths,
            max_context_tokens=512,
            output_dir="results",
            analysis_dir="legacy/pilot/analysis",
            tag=f"seed_{seed}",
            seed=seed,
            skip_minicheck=args.skip_minicheck,
        )


if __name__ == "__main__":
    main()
