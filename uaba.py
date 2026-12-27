"""Top-level selector shim delegating to `uncertainty_rag.selectors` and `uncertainty_rag.nested`."""

from uncertainty_rag.nested import NestedContext, build_nested_context, compute_cross_depth_stability
from uncertainty_rag.selectors import (
    SelectionResult,
    compute_submodular_utility,
    dc_uaba_target_budget,
    select_dc_uaba,
    select_uaba_orig,
)

__all__ = [
    "NestedContext",
    "SelectionResult",
    "build_nested_context",
    "compute_cross_depth_stability",
    "compute_submodular_utility",
    "dc_uaba_target_budget",
    "select_dc_uaba",
    "select_uaba_orig",
]
