"""Top-level retriever shim delegating to `uncertainty_rag.retriever`."""

from uncertainty_rag.retriever import (
    CandidatePool,
    HybridRetriever,
    chunk_passages,
    full_passages,
    gini_coefficient,
    normalized_entropy,
    rank_weighted_entropy,
)

__all__ = [
    "CandidatePool",
    "HybridRetriever",
    "chunk_passages",
    "full_passages",
    "gini_coefficient",
    "normalized_entropy",
    "rank_weighted_entropy",
]
