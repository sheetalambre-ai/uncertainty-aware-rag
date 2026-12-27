import numpy as np

from uncertainty_rag.cache import SQLiteCache
from uncertainty_rag.generator import clean_generation


def test_clean_generation_preserves_normal_words():
    # Regression test for legacy bug that stripped 'assistant', 'user', 'system' substrings
    assert clean_generation("ecosystem") == "ecosystem"
    assert clean_generation("an abuser of power") == "an abuser of power"
    assert clean_generation("assistant coach") == "assistant coach"
    assert clean_generation("solar system") == "solar system"
    # Still strips leading role labels and special tokens
    assert clean_generation("Assistant: Answer: The answer is John Ford.") == "John Ford"
    assert clean_generation("Paris<|im_end|>ignored") == "Paris"


def test_sqlite_cache_roundtrip(tmp_path):
    db = str(tmp_path / "test_cache.sqlite")
    c = SQLiteCache(db)
    c.set_json("gen", "k1", {"prediction": "Paris", "nll": 0.12})
    assert c.get_json("gen", "k1")["prediction"] == "Paris"

    calls = {"n": 0}

    def fake_embed(texts):
        calls["n"] += 1
        return np.ones((len(texts), 4), dtype=np.float32) * 0.5

    m1 = c.get_or_compute_embeddings("m", ["a", "b", "a"], fake_embed)
    assert m1.shape == (3, 4)
    assert calls["n"] == 1
    m2 = c.get_or_compute_embeddings("m", ["a", "b"], fake_embed)
    assert np.allclose(m1[:2], m2)
    assert calls["n"] == 1  # served entirely from cache
    c.close()

    # Verify persistence across reopen
    c2 = SQLiteCache(db)
    assert c2.get_json("gen", "k1")["prediction"] == "Paris"
    assert c2.stats()["vec_entries"] == 2
    c2.close()


def test_nli_cache_preserves_nonzero_latency(tmp_path):
    from uncertainty_rag.cache import make_key
    from uncertainty_rag.config import ExperimentConfig
    from uncertainty_rag.grounding import NLIGrounder, _make_hypothesis

    db = str(tmp_path / "nli_lat_cache.sqlite")
    c = SQLiteCache(db)
    cfg = ExperimentConfig(offline=True)
    grd = NLIGrounder("dummy/nli", config=cfg, cache=c)
    ns = "nli:dummy/nli"
    q = "Where is the Eiffel Tower?"
    pred = "Paris"
    doc = "The Eiffel Tower is in Paris, France."
    hyp = _make_hypothesis(q, pred)
    key = make_key("nli_v1", "dummy/nli", doc, hyp)
    c.set_json(ns, key, {"probs": [0.92, 0.06, 0.02], "latency_ms": 42.5})

    res = grd.score_batch([(q, pred, [doc])])
    # 2 pairs evaluated (full_ctx == doc, sub_doc[0] == doc) -> 2 * 42.5 = 85.0 ms
    assert abs(res[0]["nli_latency_ms"] - 85.0) < 1e-6
    assert abs(res[0]["nli_max_entail"] - 0.92) < 1e-6
    c.close()
