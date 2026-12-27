"""Deprecated: legacy merge_results.py spliced mismatched runs with incompatible entropy scales.

This script has been intentionally disabled to prevent experimental contamination.
Run unified, reproducible benchmarks via `python run_experiment.py`.
"""


def merge_results() -> None:
    raise RuntimeError(
        "merge_results.py is disabled because it spliced baseline runs (mean_entropy=0.26) "
        "with modified uncertainty-model runs (mean_entropy=0.85). "
        "Run a clean paired experiment with `python run_experiment.py`."
    )


if __name__ == "__main__":
    merge_results()
