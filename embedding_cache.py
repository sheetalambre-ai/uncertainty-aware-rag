"""Top-level cache shim delegating to `uncertainty_rag.cache.SQLiteCache`."""

from uncertainty_rag.cache import SQLiteCache, make_key

_DEFAULT_CACHE = None


def get_default_cache(db_path: str = "cache/dc_uaba_cache.sqlite") -> SQLiteCache:
    global _DEFAULT_CACHE
    if _DEFAULT_CACHE is None:
        _DEFAULT_CACHE = SQLiteCache(db_path)
    return _DEFAULT_CACHE


def batch_cached_embeddings(texts, embed_fn, model_name: str = "BAAI/bge-small-en-v1.5"):
    return get_default_cache().get_or_compute_embeddings(model_name, list(texts), embed_fn)


__all__ = ["SQLiteCache", "make_key", "get_default_cache", "batch_cached_embeddings"]
