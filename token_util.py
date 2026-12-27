"""Top-level token utility shim delegating to `uncertainty_rag.token_util`."""

from uncertainty_rag.token_util import (
    count_tokens_batch,
    document_tokens,
    get_tokenizer,
    is_using_fallback,
    normalize_whitespace,
    set_tokenizer_for_model,
    token_length,
)

normalize_text = normalize_whitespace

__all__ = [
    "count_tokens_batch",
    "document_tokens",
    "get_tokenizer",
    "is_using_fallback",
    "normalize_text",
    "normalize_whitespace",
    "set_tokenizer_for_model",
    "token_length",
]
