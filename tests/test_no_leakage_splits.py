import pytest
from uncertainty_rag.pilot.data_pipeline import (
    _stable_ctx_key,
    load_and_split_benchmark_corpus,
    load_benchmark_corpus,
    split_grouped_dev_cal_test,
    validate_dataset_integrity,
    validate_zero_split_leakage,
)


@pytest.mark.needs_datasets
def test_full_passage_audit_and_zero_leakage_splits():
    corpus = load_benchmark_corpus(n_per_dataset=12, max_words=320, seed=42, offline=True)
    audit = validate_dataset_integrity(corpus)
    assert len(audit) == 4
    by_name = {r["dataset"]: r for r in audit}

    # SQuAD v2 unanswerables have zero supporting passages; answerables contain the answer
    assert by_name["squad_v2"]["unans_with_supporting"] == 0
    assert by_name["squad_v2"]["answer_in_supporting_rate"] >= 0.90
    # HotpotQA multihop full passages preserve the gold answer reliably
    assert by_name["hotpotqa_multihop"]["answer_in_supporting_rate"] >= 0.80
    # HotpotQA fullwiki keeps QA answerability True while tracking sufficiency separately
    assert by_name["hotpotqa_fullwiki"]["n_answerable"] == by_name["hotpotqa_fullwiki"]["n_examples"]
    assert by_name["hotpotqa_fullwiki"]["n_evidence_sufficient"] < by_name["hotpotqa_fullwiki"]["n_examples"]
    # BoolQ returns full rows with CC BY-SA 3.0 recorded
    assert by_name["boolq"]["n_examples"] == 12
    assert by_name["boolq"]["license"] == "CC BY-SA 3.0"

    dev, cal, test = split_grouped_dev_cal_test(corpus, dev_frac=0.3, cal_frac=0.2, test_frac=0.5, seed=42)
    assert len(dev) + len(cal) + len(test) == len(corpus)
    g_dev = {e["group_key"] for e in dev}
    g_cal = {e["group_key"] for e in cal}
    g_test = {e["group_key"] for e in test}
    assert not (g_dev & g_cal)
    assert not (g_dev & g_test)
    assert not (g_cal & g_test)


@pytest.mark.needs_datasets
def test_isolated_splits_zero_passage_leakage():
    dev, cal, test = load_and_split_benchmark_corpus(
        n_per_dataset=15,
        max_words=320,
        dev_frac=0.30,
        cal_frac=0.20,
        test_frac=0.50,
        seed=42,
        offline=True,
    )
    report = validate_zero_split_leakage(dev, cal, test)
    for pair_key, stats in report["pairs"].items():
        assert stats["id_overlap"] == 0, pair_key
        assert stats["group_overlap"] == 0, pair_key
        assert stats["sup_sup_overlap"] == 0, pair_key
        assert stats["sup_a_in_neg_b"] == 0, pair_key
        assert stats["sup_b_in_neg_a"] == 0, pair_key
    for ds in ("squad_v2", "boolq"):
        for k, v in report["by_dataset"][ds].items():
            assert v == 0, f"{ds} {k}={v}"

    # Check HotpotQA fullwiki 0/1/2 strata exist across all 3 splits when n=15
    for sp_name, sp in (("dev", dev), ("cal", cal), ("test", test)):
        hp = [e for e in sp if e["dataset"] == "hotpotqa_fullwiki"]
        assert len(hp) >= 3, f"{sp_name} hotpotqa_fullwiki too small: {len(hp)}"
        assert len({e["num_supporting_present"] for e in hp}) == 3


def test_stable_ctx_key_is_process_deterministic():
    """SQuAD v2 context keys must not use Python's process-salted hash()."""
    import os, subprocess, sys

    k1 = _stable_ctx_key("Normans", "The Normans were a people.")
    k2 = _stable_ctx_key("Normans", "The Normans were a people.")
    assert k1 == k2
    assert len(k1.split("::")[1]) == 8
    # Spawn a fresh Python interpreter with a different PYTHONHASHSEED
    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "from uncertainty_rag.pilot.data_pipeline import _stable_ctx_key; "
            "print(_stable_ctx_key('Normans', 'The Normans were a people.'))",
        ],
        env={**os.environ, "PYTHONHASHSEED": "987654321", "PYTHONPATH": "."},
        text=True,
    ).strip()
    assert out == k1, f"ctx_key drifted across PYTHONHASHSEED: {k1} vs {out}"
