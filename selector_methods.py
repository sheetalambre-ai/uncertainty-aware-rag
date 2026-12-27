"""Top-level selectors shim delegating to `uncertainty_rag.selectors`."""

from uncertainty_rag.selectors import (
    SelectionResult,
    run_selector,
    select_car,
    select_coverage,
    select_dc_uaba,
    select_detr,
    select_greedy,
    select_mmr,
    select_selective_context,
    select_topk,
    select_uaba_orig,
)

SELECTOR_REGISTRY = {
    "TopK": select_topk,
    "Greedy": select_greedy,
    "MMR": select_mmr,
    "Coverage": select_coverage,
    "SelectiveContext": select_selective_context,
    "DETR": select_detr,
    "CAR": select_car,
    "UABA-Orig": select_uaba_orig,
    "DC-UABA": select_dc_uaba,
}

__all__ = [
    "SELECTOR_REGISTRY",
    "SelectionResult",
    "run_selector",
    "select_car",
    "select_coverage",
    "select_dc_uaba",
    "select_detr",
    "select_greedy",
    "select_mmr",
    "select_selective_context",
    "select_topk",
    "select_uaba_orig",
]
