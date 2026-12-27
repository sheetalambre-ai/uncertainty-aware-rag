import pytest
from uncertainty_rag.pilot.data_pipeline import (
    apply_retrieval_corruption,
    load_boolq,
    load_hotpotqa_multihop,
    load_hotpotqa_partial,
    load_squad_v2,
)


@pytest.mark.needs_datasets
def test_squad_v2_stratification():
    cal, test = load_squad_v2(n_cal=4, n_test=6, seed=42, offline=True)
    assert len(cal) == 4 and len(test) == 6
    assert sum(e["is_answerable"] for e in cal) == 2
    assert sum(e["is_answerable"] for e in test) == 3
    for e in cal + test:
        if not e["is_answerable"]:
            assert not any(c["is_gold"] for c in e["contexts"])
        else:
            assert sum(c["is_gold"] for c in e["contexts"]) == 1


@pytest.mark.needs_datasets
def test_hotpotqa_multihop_and_partial():
    cal_m, test_m = load_hotpotqa_multihop(n_cal=2, n_test=4, seed=42, offline=True)
    assert len(cal_m) == 2 and len(test_m) == 4
    for e in cal_m + test_m:
        assert e["num_gold_present"] >= 2
        assert sum(c["is_gold"] for c in e["contexts"]) >= 2

    cal_p, test_p = load_hotpotqa_partial(n_cal=3, n_test=6, seed=42, offline=True)
    assert len(cal_p) == 3 and len(test_p) == 6
    vals = {e["num_gold_present"] for e in cal_p + test_p}
    assert 0 in vals and 2 in vals


@pytest.mark.needs_datasets
def test_boolq_and_corruption():
    cal, test = load_boolq(n_cal=4, n_test=4, seed=42, offline=True)
    assert len(cal) == 4 and len(test) == 4
    for e in cal + test:
        assert e["answers"][0] in ("yes", "no")
        assert sum(c["is_gold"] for c in e["contexts"]) == 1

    c0 = apply_retrieval_corruption(test, drop_rate=0.0, seed=42)
    assert all(e["num_gold_present"] == 1 for e in c0)
    c1 = apply_retrieval_corruption(test, drop_rate=1.0, seed=42)
    assert all(e["num_gold_present"] == 0 and not e["is_answerable"] for e in c1)
