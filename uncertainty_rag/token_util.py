"""Fast, deterministic token accounting with cached HF tokenizer and offline fallback."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Iterable, List, Optional, Union

_TOKENIZER = None
_TOKENIZER_NAME: Optional[str] = None
_USING_FALLBACK: bool = False
_FALLBACK_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def normalize_whitespace(text: Optional[str]) -> str:
    if text is None:
        return ""
    return " ".join(str(text).split())


def get_tokenizer(model_name: str = "google/flan-t5-base", offline: bool = True):
    """Lazily load and cache a Hugging Face tokenizer.

    Falls back to a deterministic regex tokenizer if the HF tokenizer cannot be loaded
    (e.g., offline without cache), setting `is_using_fallback()` to True.
    """
    global _TOKENIZER, _TOKENIZER_NAME, _USING_FALLBACK
    if _TOKENIZER is not None and _TOKENIZER_NAME == model_name:
        return _TOKENIZER

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if offline:
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
            local_files_only=offline,
        )
        _TOKENIZER = tok
        _TOKENIZER_NAME = model_name
        _USING_FALLBACK = False
        return tok
    except Exception:
        _TOKENIZER = None
        _TOKENIZER_NAME = model_name
        _USING_FALLBACK = True
        return None


def set_tokenizer_for_model(model_name: str, offline: bool = True) -> bool:
    """Explicitly select the canonical tokenizer; returns True if HF tokenizer loaded."""
    token_length.cache_clear()
    tok = get_tokenizer(model_name=model_name, offline=offline)
    return tok is not None


def is_using_fallback() -> bool:
    return _USING_FALLBACK


@lru_cache(maxsize=65536)
def token_length(text: str) -> int:
    """Canonical token count for a single string (cached in-memory)."""
    norm = normalize_whitespace(text)
    if not norm:
        return 0
    if _TOKENIZER is not None:
        return len(_TOKENIZER.encode(norm, add_special_tokens=False))
    # Fallback regex tokenization when HF tokenizer is not explicitly initialized
    return len(_FALLBACK_RE.findall(norm))


def document_tokens(doc: Union[str, Iterable[str]]) -> int:
    if isinstance(doc, str):
        return token_length(doc)
    return sum(token_length(x) for x in doc)


def count_tokens_batch(texts: List[str]) -> List[int]:
    return [token_length(t) for t in texts]
