import numpy as np
import pandas as pd

from uncertainty_rag.metrics import cluster_paired_comparison
from uncertainty_rag.policies import _select_adaptive_k, _simulate_iterative_policy


def _synthetic_nested_df():
    rows = []
    for q in range(6):
        for di, dk in enumerate([1, 2, 4]):
            rows.append(
                {
                    "id": f"q{q}",
                    "group_key": f"g{q // 2}",
                    "dataset": "squad_v2",
                    "query_type": "factoid",
                    "is_answerable": 1,
                    "evidence_sufficient": 1,
                    "num_supporting_present": 1,
                    "depth_k": dk,
                    "depth_idx": di,
                    "context_tokens": 100 * dk,
                    "input_tokens": 120 * dk,
                    "generated_tokens": 5 + di,
                    "retrieval_latency_ms": 10.0,
                    "gen_latency_ms": 20.0 * (di + 1),
                    "nli_latency_ms": 15.0,
                    "prediction": "Paris",
                    "abstained": 0,
                    "hallucinated": 0,
                    "f1": 1.0 if di >= (q % 3) else 0.0,
                    "em": 1.0 if di >= (q % 3) else 0.0,
                    "rouge_l": 1.0 if di >= (q % 3) else 0.0,
                    "error": 0 if di >= (q % 3) else 1,
                    "loss_f1": 0.0 if di >= (q % 3) else 1.0,
                    "gold_recall": 1.0,
                    "gold_mrr": 1.0,
                    "gold_ndcg": 1.0,
                    "multihop_full_recall": 1.0,
                    "minicheck_support": 0.9,
                    "ret_gap_idx": 1 if q < 3 else 3,
                    "ret_entropy": 0.3,
                    "pred_r": 0.1 if di >= (q % 3) else 0.9,
                }
            )
    return pd.DataFrame(rows)


def test_iterative_cost_accounting_and_adaptive_k():
    df = _synthetic_nested_df()
    sim = _simulate_iterative_policy(df, risk_col="pred_r", tau_stop=0.5, depths=[1, 2, 4], policy_name="NCD-Gate", uses_nli=True)
    # q0 stops at k=1 -> 1 call, 120 in_tok, 5 gen_tok
    r0 = sim[sim["id"] == "q0"].iloc[0]
    assert r0["slm_calls"] == 1 and r0["nli_calls"] == 1
    assert r0["input_tokens_total"] == 120 and r0["generated_tokens_total"] == 5
    # q2 stops at k=4 -> 3 calls, 120+240+480=840 in_tok, 5+6+7=18 gen_tok
    r2 = sim[sim["id"] == "q2"].iloc[0]
    assert r2["slm_calls"] == 3 and r2["nli_calls"] == 3
    assert r2["input_tokens_total"] == 840 and r2["generated_tokens_total"] == 18
    assert r2["total_latency_ms"] == 10.0 + (20.0 + 40.0 + 60.0) + (15.0 * 3)

    ak = _select_adaptive_k(df, depths=[1, 2, 4], buffer=0)
    assert ak[ak["id"] == "q0"].iloc[0]["final_depth"] == 1
    assert ak[ak["id"] == "q4"].iloc[0]["final_depth"] == 4
    assert (ak["slm_calls"] == 1).all() and (ak["nli_calls"] == 0).all()


def test_cluster_paired_comparison():
    rng = np.random.default_rng(42)
    x = rng.normal(0.7, 0.1, size=40)
    y = x - 0.15 + rng.normal(0.0, 0.05, size=40)
    clusters = [f"article_{i // 4}" for i in range(40)]
    res = cluster_paired_comparison(x, y, clusters, n_boot=500, n_perm=1000, seed=42)
    assert res["n_questions"] == 40
    assert res["n_clusters"] == 10
    assert res["mean_diff"] > 0.08
    assert res["ci_lower"] > 0.0


def test_3action_early_futility_abstention_saves_calls():
    rows = []
    for di, dk in enumerate([1, 2, 4, 6]):
        rows.append(
            {
                "id": "unans_q",
                "group_key": "g_u",
                "dataset": "squad_v2",
                "query_type": "factoid",
                "is_answerable": 0,
                "evidence_sufficient": 0,
                "num_supporting_present": 0,
                "depth_k": dk,
                "depth_idx": di,
                "context_tokens": 100 * dk,
                "input_tokens": 120 * dk,
                "generated_tokens": 6,
                "retrieval_latency_ms": 10.0,
                "gen_latency_ms": 20.0,
                "nli_latency_ms": 10.0,
                "prediction": "wrong guess",
                "abstained": 0,
                "hallucinated": 1,
                "f1": 0.0,
                "em": 0.0,
                "rouge_l": 0.0,
                "error": 1,
                "loss_f1": 1.0,
                "gold_recall": 0.0,
                "gold_mrr": 0.0,
                "gold_ndcg": 0.0,
                "multihop_full_recall": 0.0,
                "minicheck_support": 0.1,
                "pred_r": 0.92,
                "stab_entail_delta": 0.0,
                "nli_max_entail": 0.10,
            }
        )
    df = pd.DataFrame(rows)
    sim = _simulate_iterative_policy(
        df, risk_col="pred_r", tau_stop=0.3, depths=[1, 2, 4, 6], policy_name="NCD-Gate-3Action", uses_nli=True, tau_futile=0.80
    )
    r = sim.iloc[0]
    assert r["action_taken"] == "early_futility_abstain"
    assert r["slm_calls"] == 2  # stops at k=2 instead of wasting calls on k=4,6!
    assert r["final_abstained"] == 1
    assert r["hallucinated"] == 0
    assert r["f1"] == 1.0


def test_legacy_root_shims_import_cleanly():
    import config
    import data_pipeline
    import embedding_cache
    import generator
    import metrics
    import reranker
    import retriever
    import selector_methods
    import token_util
    import uaba

    assert config.RERANK_MODEL == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert "Qwen2.5-3B" not in str(config.CROSS_SLMS)
    assert hasattr(data_pipeline, "validate_dataset_integrity")
    assert hasattr(generator, "clean_generation")
    assert hasattr(metrics, "cluster_paired_comparison")
    assert hasattr(uaba, "build_nested_context")
    assert hasattr(selector_methods, "SELECTOR_REGISTRY")
    assert hasattr(embedding_cache, "SQLiteCache")
    assert hasattr(reranker, "CrossEncoderReranker")
    assert hasattr(retriever, "HybridRetriever")
    assert hasattr(token_util, "token_length")


def test_dev_only_c_selection_and_uniform_schema():
    from uncertainty_rag.policies import AB_RAG_COLS, GRD_COLS, RET_COLS, STAB_COLS, GEN_COLS, run_all_policies

    rng = np.random.default_rng(123)
    rows = []
    for sp, n_q in (("dev", 18), ("cal", 12), ("test", 18)):
        for qi in range(n_q):
            for di, dk in enumerate([1, 2, 4]):
                err = int(rng.uniform() < (0.2 if di >= 1 else 0.7))
                rec = {
                    "split": sp,
                    "id": f"{sp}_q{qi}",
                    "group_key": f"{sp}_g{qi // 2}",
                    "dataset": "squad_v2",
                    "query_type": "factoid",
                    "is_answerable": 1 if qi % 2 == 0 else 0,
                    "evidence_sufficient": 1,
                    "num_supporting_present": 1,
                    "depth_k": dk,
                    "depth_idx": di,
                    "context_tokens": 80 * dk,
                    "input_tokens": 100 * dk,
                    "generated_tokens": 4,
                    "retrieval_latency_ms": 25.0,
                    "selection_latency_ms": 1.0,
                    "gen_latency_ms": 30.0,
                    "nli_latency_ms": 40.0,
                    "prediction": "ans" if err == 0 else "bad",
                    "abstained": 0,
                    "hallucinated": err if qi % 2 == 1 else 0,
                    "f1": 1.0 - err,
                    "em": 1.0 - err,
                    "rouge_l": 1.0 - err,
                    "error": err,
                    "loss_f1": float(err),
                    "gold_recall": 1.0,
                    "gold_mrr": 1.0,
                    "gold_ndcg": 1.0,
                    "multihop_full_recall": 1.0,
                    "minicheck_support": 0.9 if err == 0 else 0.1,
                    "ret_gap_idx": 1.0,
                    "num_selected": dk,
                }
                for c in set(RET_COLS + GEN_COLS + GRD_COLS + STAB_COLS + AB_RAG_COLS):
                    rec[c] = float(rng.normal(0.0, 1.0))
                rec["gen_nll"] = float(0.1 + 1.5 * err + abs(rng.normal(0.0, 0.2)))
                rec["nli_max_entail"] = float(0.85 if err == 0 else 0.2)
                rec["stab_exact"] = float(1.0 if di > 0 and err == 0 else 0.0)
                rec["stab_entail_delta"] = 0.0
                rows.append(rec)

    nested_df = pd.DataFrame(rows)
    tk_df = nested_df[nested_df["depth_idx"] == 0].copy()
    ua_df = nested_df[nested_df["depth_idx"] == 1].copy()
    pol_df, params = run_all_policies(nested_df, tk_df, ua_df, depths=[1, 2, 4], seed=42)
    assert pol_df["action_taken"].isna().sum() == 0
    assert pol_df["futile_abstained"].isna().sum() == 0
    assert "selected_c0" in params["policies"]["NCD-Gate"]
    assert "selected_c" in params["policies"]["AB-RAG (Learned)"]
    assert "selected_c" in params["policies"]["Sufficient-Context-Gate"]
    assert "AB-RAG-TF" in params["policies"]
    assert "Axiomatic-UE Gate" in params["policies"]
    assert len(params["crc_audit_rows"]) == 8  # 4 alphas x (question + cluster)


def test_faithful_2025_2026_baselines_present_and_bounded():
    from uncertainty_rag.policies import (
        compute_ab_rag_training_free_risk,
        compute_axiomatic_calibrated_risk,
    )

    df = pd.DataFrame(
        {
            "gen_nll": [0.05, 0.5, 2.5, 10.0],
            "nli_max_entail": [0.95, 0.6, 0.1, 0.0],
            "ret_entropy": [0.1, 0.4, 0.8, 1.0],
            "ret_top1_prob": [0.95, 0.7, 0.3, 0.05],
        }
    )
    r_ab = compute_ab_rag_training_free_risk(df)
    r_ax = compute_axiomatic_calibrated_risk(df)
    assert r_ab.shape == (4,) and r_ax.shape == (4,)
    assert np.all((r_ab >= 0.0) & (r_ab <= 1.0))
    assert np.all((r_ax >= 0.0) & (r_ax <= 1.0))
    # Monotonically increasing risk as all uncertainty signals worsen
    assert np.all(np.diff(r_ab) > 0.0)
    assert np.all(np.diff(r_ax) > 0.0)


def test_axiomatic_ue_retrieval_monotonicity():
    from uncertainty_rag.policies import compute_axiomatic_calibrated_risk

    df_ret = pd.DataFrame(
        {
            "gen_nll": [0.4, 0.4, 0.4],
            "nli_max_entail": [0.5, 0.5, 0.5],
            "ret_top1_prob": [0.1, 0.5, 0.9],
        }
    )
    r_ret = compute_axiomatic_calibrated_risk(df_ret)
    # Increasing retrieval confidence strictly decreases Axiomatic-UE risk
    assert r_ret[0] > r_ret[1] > r_ret[2]

    df_grd = pd.DataFrame(
        {
            "gen_nll": [0.4, 0.4, 0.4],
            "nli_max_entail": [0.1, 0.5, 0.9],
            "ret_top1_prob": [0.5, 0.5, 0.5],
        }
    )
    r_grd = compute_axiomatic_calibrated_risk(df_grd)
    assert r_grd[0] > r_grd[1] > r_grd[2]


def test_ncd_no_grounding_has_zero_nli_derived_features():
    from uncertainty_rag.policies import POLICY_FEATURE_SETS

    ng_cols = POLICY_FEATURE_SETS["NCD-NoGrounding"]
    forbidden = {"nli_max_entail", "nli_full_entail", "nli_max_contra", "nli_mean_neutral", "nli_chunk_conflict", "span_grounding", "stab_entail_delta", "stab_x_entail", "stab_x_ungrounded", "flipped_x_ungrounded"}
    assert not (set(ng_cols) & forbidden), f"NLI-derived features leaked into NCD-NoGrounding: {set(ng_cols) & forbidden}"


def test_ethical_metrics_abstention_grounding_and_context_faithful_f1():
    rows = [
        # Answerable question where model outputs wrong ungrounded answer -> unsupported_answer=1
        {
            "id": "ans_wrong",
            "group_key": "g1",
            "dataset": "squad_v2",
            "query_type": "factoid",
            "is_answerable": 1,
            "evidence_sufficient": 1,
            "num_supporting_present": 1,
            "depth_k": 1,
            "depth_idx": 0,
            "context_tokens": 100,
            "input_tokens": 120,
            "generated_tokens": 3,
            "retrieval_latency_ms": 10.0,
            "gen_latency_ms": 20.0,
            "nli_latency_ms": 15.0,
            "prediction": "hallucinated entity",
            "abstained": 0,
            "hallucinated": 0,
            "f1": 0.0,
            "em": 0.0,
            "rouge_l": 0.0,
            "error": 1,
            "loss_f1": 1.0,
            "gold_recall": 1.0,
            "gold_mrr": 1.0,
            "gold_ndcg": 1.0,
            "multihop_full_recall": 1.0,
            "minicheck_support": 0.1,
            "nli_max_entail": 0.08,
            "pred_r": 0.9,
        },
        # hotpotqa_fullwiki with 0 supporting passages where model obeyed prompt ("unknown")
        {
            "id": "hp0_abstain",
            "group_key": "g2",
            "dataset": "hotpotqa_fullwiki",
            "query_type": "factoid",
            "is_answerable": 1,
            "evidence_sufficient": 0,
            "num_supporting_present": 0,
            "depth_k": 1,
            "depth_idx": 0,
            "context_tokens": 100,
            "input_tokens": 120,
            "generated_tokens": 1,
            "retrieval_latency_ms": 10.0,
            "gen_latency_ms": 20.0,
            "nli_latency_ms": 15.0,
            "prediction": "unknown",
            "abstained": 1,
            "hallucinated": 0,
            "f1": 0.0,
            "em": 0.0,
            "rouge_l": 0.0,
            "error": 1,
            "loss_f1": 1.0,
            "gold_recall": 0.0,
            "gold_mrr": 0.0,
            "gold_ndcg": 0.0,
            "multihop_full_recall": 0.0,
            "minicheck_support": 1.0,
            "nli_max_entail": 0.0,
            "pred_r": 0.2,
        },
    ]
    df = pd.DataFrame(rows)
    sim = _simulate_iterative_policy(df, risk_col="pred_r", tau_stop=0.5, depths=[1], policy_name="test", uses_nli=True, crc_threshold=0.5)
    r_w = sim[sim["id"] == "ans_wrong"].iloc[0]
    # CRC forced abstention -> minicheck_accepted_only MUST be NaN (never inflated to 1.0!)
    assert r_w["crc_abstained"] == 1
    assert np.isnan(r_w["minicheck_accepted_only"])

    sim_nocrc = _simulate_iterative_policy(df, risk_col="pred_r", tau_stop=1.0, depths=[1], policy_name="test", uses_nli=True)
    r_w2 = sim_nocrc[sim_nocrc["id"] == "ans_wrong"].iloc[0]
    assert r_w2["unsupported_answer"] == 1
    assert r_w2["hallucinated"] == 0
    assert abs(r_w2["minicheck_accepted_only"] - 0.1) < 1e-9

    r_hp = sim_nocrc[sim_nocrc["id"] == "hp0_abstain"].iloc[0]
    assert r_hp["f1"] == 0.0  # standard QA F1 preserved verbatim
    assert r_hp["f1_context_faithful"] == 1.0  # dual score rewards faithful abstention
    assert np.isnan(r_hp["minicheck_accepted_only"])
