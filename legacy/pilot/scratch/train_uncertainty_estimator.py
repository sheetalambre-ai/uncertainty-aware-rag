"""Deprecated: legacy scratch script created a hidden `checkpoints/uncertainty_model.pkl`.

That pickle silently overrode UABA's retrieval entropy signal in baseline comparisons
and risked experimental contamination. All uncertainty models are now fit strictly inside
`uncertainty_rag.pilot.policies` using GroupKFold cross-validation on the `dev` split only.
"""


def train_estimator() -> None:
    raise RuntimeError(
        "train_uncertainty_estimator.py is deprecated to prevent silent pickle overrides. "
        "Use `python run_nested_benchmark.py` for leakage-free GroupKFold training on dev."
    )


if __name__ == "__main__":
    train_estimator()
