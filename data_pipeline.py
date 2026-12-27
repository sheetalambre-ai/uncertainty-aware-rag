"""Top-level data pipeline shim delegating to `uncertainty_rag.data_pipeline`.

Uses only verified permissive-license datasets (CC BY-SA 3.0/4.0), full passages,
explicit `is_supporting` labels, and zero-leakage grouped splits.
No models are loaded at import time.
"""

from uncertainty_rag.data_pipeline import (
    DATASET_LICENSES,
    apply_retrieval_corruption,
    clean_text,
    detect_query_type,
    load_all_datasets,
    load_benchmark_corpus,
    load_boolq,
    load_boolq_all,
    load_hotpotqa_fullwiki_all,
    load_hotpotqa_multihop,
    load_hotpotqa_multihop_all,
    load_hotpotqa_partial,
    load_squad_v2,
    load_squad_v2_all,
    split_grouped_dev_cal_test,
    validate_dataset_integrity,
)

__all__ = [
    "DATASET_LICENSES",
    "apply_retrieval_corruption",
    "clean_text",
    "detect_query_type",
    "load_all_datasets",
    "load_benchmark_corpus",
    "load_boolq",
    "load_boolq_all",
    "load_hotpotqa_fullwiki_all",
    "load_hotpotqa_multihop",
    "load_hotpotqa_multihop_all",
    "load_hotpotqa_partial",
    "load_squad_v2",
    "load_squad_v2_all",
    "split_grouped_dev_cal_test",
    "validate_dataset_integrity",
]
