"""Controlled Retrieval-Corruption Stress-Test (0% vs 100% supporting-passage drop).

Tests whether frozen dev-tuned risk models (Confidence-Only, AB-RAG-TF, Axiomatic-UE,
AB-RAG (Learned), Sufficient-Context-Gate, NCD-Gate, NCD-Gate-3Action, and Cluster-CRC)
detect complete evidence loss and avoid confident hallucinations on answerable test questions
(ZERO test-set fitting!).
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from uncertainty_rag.cache import SQLiteCache
from uncertainty_rag.pilot.calibration import conformal_risk_control_cluster_threshold
from uncertainty_rag.config import ExperimentConfig, set_all_seeds
from uncertainty_rag.pilot.data_pipeline import (
    apply_retrieval_corruption,
    load_and_split_benchmark_corpus,
)
from uncertainty_rag.generator import SLMGenerator
from uncertainty_rag.grounding import NLIGrounder
from uncertainty_rag.metrics import auroc_score, exact_match_score, f1_score, is_abstention
from uncertainty_rag.pilot.nested import build_nested_context, compute_cross_depth_stability
from uncertainty_rag.pilot.policies import (
    POLICY_FEATURE_SETS,
    _simulate_iterative_policy,
    _tune_futility_threshold,
    _tune_stop_threshold,
    compute_ab_rag_training_free_risk,
    compute_axiomatic_calibrated_risk,
    fit_depth_risk_model,
    predict_depth_risk,
)
from uncertainty_rag.retriever import HybridRetriever
from uncertainty_rag.token_util import set_tokenizer_for_model


def main() -> None:
    p = argparse.ArgumentParser(description="Controlled 0% vs 100% retrieval-corruption stress test")
    p.add_argument("--model", type=str, default="google/flan-t5-base")
    p.add_argument("--tag", type=str, default="flan_t5_s42")
    p.add_argument("--base-raw", type=str, default="")
    p.add_argument("--n-per-dataset", type=int, default=30)
    p.add_argument("--n-per-ds-test", type=int, default=6)
    p.add_argument("--depths", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--max-context-tokens", type=int, default=384)
    p.add_argument("--results-dir", type=str, default="results/multiseed")
    p.add_argument("--analysis-dir", type=str, default="legacy/pilot/analysis/multiseed")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t0 = time.perf_counter()
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.analysis_dir, exist_ok=True)
    set_all_seeds(args.seed)

    base_raw = args.base_raw or os.path.join(args.results_dir, f"nested_raw_{args.tag}.csv")
    cfg = ExperimentConfig(seed=args.seed, offline=True, max_context_words=320)
    set_tokenizer_for_model(args.model, offline=True)
    cache = SQLiteCache(cfg.cache_db_path)
    retriever = HybridRetriever(cfg, cache=cache)
    generator = SLMGenerator(args.model, cfg, cache=cache)
    grounder = NLIGrounder(cfg.nli_model, cfg, cache=cache)

    # 1. Fit frozen risk models & thresholds strictly on dev/cal CSV
    base_df = pd.read_csv(base_raw)
    all_depths_base = sorted(int(d) for d in base_df["depth_k"].unique())
    dev_df = base_df[base_df["split"] == "dev"].copy()
    cal_df = base_df[base_df["split"] == "cal"].copy()

    bundles: Dict[str, Any] = {}
    taus: Dict[str, float] = {}
    for pname in ("AB-RAG (Learned)", "Sufficient-Context-Gate", "NCD-Gate"):
        cols = POLICY_FEATURE_SETS[pname]
        use_stab = "stab_exact" in cols
        b, oof = fit_depth_risk_model(dev_df, cols, use_stability=use_stab, c_val=None, seed=args.seed)
        dev_df[f"r_{pname}"] = oof
        cal_df[f"r_{pname}"] = predict_depth_risk(cal_df, b)
        bundles[pname] = b
        taus[pname] = _tune_stop_threshold(dev_df, f"r_{pname}", depths=all_depths_base, cost_penalty=0.025, uses_nli=True)

    tau_futile = _tune_futility_threshold(dev_df, "r_NCD-Gate", taus["NCD-Gate"], depths=all_depths_base, cost_penalty=0.025)
    cal_sim = _simulate_iterative_policy(cal_df, "r_NCD-Gate", taus["NCD-Gate"], depths=all_depths_base, policy_name="NCD-Gate", uses_nli=True)
    lam_crc20 = conformal_risk_control_cluster_threshold(
        cal_sim["pred_risk"].to_numpy(),
        cal_sim["raw_loss_f1"].to_numpy(),
        cal_sim["group_key"].astype(str).tolist(),
        alpha=0.20,
        b_max=1.0,
    )

    # 2. Deterministically select answerable test questions from the matching isolated split
    _, _, test_ex = load_and_split_benchmark_corpus(
        n_per_dataset=args.n_per_dataset,
        max_words=320,
        dev_frac=0.30,
        cal_frac=0.20,
        test_frac=0.50,
        seed=args.seed,
        offline=True,
        embed_fn=retriever.embed_texts,
        cache=cache,
        embed_model_name=cfg.embed_model,
    )
    selected: List[Dict[str, Any]] = []
    for ds_name in ("squad_v2", "hotpotqa_multihop", "boolq"):
        cands = [e for e in test_ex if e["dataset"] == ds_name and e["is_answerable"]][: args.n_per_ds_test]
        selected.extend(cands)
    print(f"[Corruption:{args.tag}] Selected {len(selected)} answerable test Q (0% vs 100% drop)", flush=True)

    sel_ids = {e["id"] for e in selected}
    depths = sorted(int(d) for d in args.depths)
    clean_df = base_df[(base_df["split"] == "test") & (base_df["id"].isin(sel_ids)) & (base_df["depth_k"].isin(depths))].copy()
    clean_df["condition"] = "clean_0pct"

    # Corrupt using strictly within-selected distractor pool
    corrupted_ex = apply_retrieval_corruption(selected, drop_rate=1.0, seed=args.seed)
    pending = []
    for i, ex in enumerate(corrupted_ex):
        pool = retriever.retrieve(ex["question"], ex["contexts"], seed=args.seed + 500 + i, deterministic=True, use_full_passages=True)
        for d_idx, dk in enumerate(depths):
            nc = build_nested_context(pool, depth_k=dk, max_context_tokens=args.max_context_tokens)
            pending.append({
                "id": ex["id"],
                "group_key": ex["group_key"],
                "dataset": ex["dataset"],
                "query_type": ex["query_type"],
                "depth_k": dk,
                "depth_idx": d_idx,
                "question": ex["question"],
                "answers": ex["answers"],
                "passages": nc.passages,
                "context_tokens": nc.used_tokens,
                "ret_features": pool.ret_features,
                "retrieval_latency_ms": pool.retrieval_latency_ms,
            })

    print(f"[Corruption:{args.tag}] Generating {len(pending)} corrupted prompts on {args.model}...", flush=True)
    gen_outs = generator.generate_batch([(p["question"], p["passages"], p["query_type"]) for p in pending])
    print(f"[Corruption:{args.tag}] NLI grounding {len(pending)} corrupted outputs...", flush=True)
    grd_outs = grounder.score_batch([(p["question"], g["prediction"], p["passages"]) for p, g in zip(pending, gen_outs)])

    corr_rows = []
    for p, g, grd in zip(pending, gen_outs, grd_outs):
        pred = g["prediction"]
        ab = int(is_abstention(pred))
        f1 = f1_score(pred, p["answers"], is_answerable=False)
        em = exact_match_score(pred, p["answers"], is_answerable=False)
        corr_rows.append({
            "condition": "corrupt_100pct",
            "id": p["id"],
            "group_key": p["group_key"],
            "dataset": p["dataset"],
            "query_type": p["query_type"],
            "is_answerable": 0,
            "evidence_sufficient": 0,
            "num_supporting_present": 0,
            "depth_k": p["depth_k"],
            "depth_idx": p["depth_idx"],
            "question": p["question"],
            "answer_primary": p["answers"][0],
            "prediction": pred,
            "f1": float(f1),
            "em": float(em),
            "rouge_l": float(f1),
            "error": int(f1 < 0.5),
            "loss_f1": float(1.0 - f1),
            "abstained": ab,
            "hallucinated": int(ab == 0),
            "gold_recall": 0.0,
            "gold_mrr": 0.0,
            "gold_ndcg": 0.0,
            "multihop_full_recall": 0.0,
            "minicheck_support": float("nan"),
            "input_tokens": int(g["input_tokens"]),
            "generated_tokens": int(g["generated_tokens"]),
            "context_tokens": int(p["context_tokens"]),
            "retrieval_latency_ms": float(p["retrieval_latency_ms"]),
            "gen_latency_ms": float(g["gen_latency_ms"]),
            "nli_latency_ms": float(grd["nli_latency_ms"]),
            **p["ret_features"],
            "gen_nll": float(g["gen_nll"]),
            "gen_token_entropy": float(g["gen_token_entropy"]),
            "gen_max_entropy": float(g["gen_max_entropy"]),
            "gen_min_prob": float(g["gen_min_prob"]),
            "gen_logit_margin": float(g["gen_logit_margin"]),
            "gen_num_tokens": float(g["gen_num_tokens"]),
            "gen_abstained": float(g["gen_abstained"]),
            "nli_max_entail": float(grd["nli_max_entail"]),
            "nli_full_entail": float(grd["nli_full_entail"]),
            "nli_max_contra": float(grd["nli_max_contra"]),
            "nli_mean_neutral": float(grd["nli_mean_neutral"]),
            "nli_chunk_conflict": float(grd["nli_chunk_conflict"]),
            "span_grounding": float(grd["span_grounding"]),
        })
    corr_df = pd.DataFrame(corr_rows)
    uniq_p = list(dict.fromkeys(corr_df["prediction"].astype(str).tolist()))
    p_emb = {s: e for s, e in zip(uniq_p, retriever.cached_embed(uniq_p))}
    stab_list = [{} for _ in range(len(corr_df))]
    for qid, grp in corr_df.groupby("id", sort=False):
        gs = grp.sort_values("depth_idx")
        prev_r, prev_e = None, None
        for idx, row in gs.iterrows():
            rd = row.to_dict()
            ce = p_emb.get(str(rd["prediction"]))
            stab_list[int(idx)] = compute_cross_depth_stability(prev_r, rd, prev_e, ce)
            prev_r, prev_e = rd, ce
    corr_df = pd.concat([corr_df, pd.DataFrame(stab_list, index=corr_df.index)], axis=1)

    both = pd.concat([clean_df, corr_df], ignore_index=True, sort=False)
    both["r_Confidence-Only"] = 1.0 - np.exp(-np.clip(both["gen_nll"].to_numpy(dtype=np.float64), 0.0, 20.0))
    both["r_AB-RAG-TF"] = compute_ab_rag_training_free_risk(both)
    both["r_Axiomatic-UE"] = compute_axiomatic_calibrated_risk(both)
    for pname, b in bundles.items():
        both[f"r_{pname}"] = predict_depth_risk(both, b)

    raw_out = os.path.join(args.results_dir, f"corruption_raw_{args.tag}.csv")
    both.to_csv(raw_out, index=False)

    y_corr = (both["condition"] == "corrupt_100pct").astype(int).to_numpy()
    summary_rows = []
    for rname in ("Confidence-Only", "AB-RAG-TF", "Axiomatic-UE", "AB-RAG (Learned)", "Sufficient-Context-Gate", "NCD-Gate"):
        rc = f"r_{rname}"
        m_clean = float(both.loc[both["condition"] == "clean_0pct", rc].mean())
        m_corrupt = float(both.loc[both["condition"] == "corrupt_100pct", rc].mean())
        summary_rows.append({
            "tag": args.tag,
            "model_name": args.model,
            "risk_model": rname,
            "n_questions": len(selected),
            "mean_risk_clean": round(m_clean, 4),
            "mean_risk_corrupt": round(m_corrupt, 4),
            "risk_shift": round(m_corrupt - m_clean, 4),
            "corruption_detect_auroc": round(auroc_score(both[rc].to_numpy(), y_corr), 4),
        })

    c_only = both[both["condition"] == "corrupt_100pct"].copy()
    sim_ncd = _simulate_iterative_policy(c_only, "r_NCD-Gate", taus["NCD-Gate"], depths, "NCD-Gate", uses_nli=True)
    sim_3a = _simulate_iterative_policy(c_only, "r_NCD-Gate", taus["NCD-Gate"], depths, "NCD-Gate-3Action", uses_nli=True, tau_futile=tau_futile)
    sim_crc = _simulate_iterative_policy(c_only, "r_NCD-Gate", taus["NCD-Gate"], depths, "NCD-Gate+ClusterCRC(0.20)", uses_nli=True, crc_threshold=lam_crc20)

    sdf = pd.DataFrame(summary_rows)
    sdf.to_csv(os.path.join(args.analysis_dir, f"corruption_pilot_{args.tag}.csv"), index=False)

    pol_rows = []
    for sim_df in (sim_ncd, sim_3a, sim_crc):
        pol_rows.append({
            "tag": args.tag,
            "model_name": args.model,
            "policy": sim_df["policy"].iloc[0],
            "abstain_rate_corrupt": round(float(sim_df["final_abstained"].mean()), 4),
            "halluc_rate_corrupt": round(float(sim_df["hallucinated"].mean()), 4),
            "early_futility_rate": round(float(sim_df["futile_abstained"].mean()), 4),
            "slm_calls_corrupt": round(float(sim_df["slm_calls"].mean()), 3),
            "input_tok_corrupt": round(float(sim_df["input_tokens_total"].mean()), 1),
        })
    pdf = pd.DataFrame(pol_rows)
    pdf.to_csv(os.path.join(args.analysis_dir, f"corruption_policies_{args.tag}.csv"), index=False)

    print(f"\n=== CORRUPTION SUMMARY ({args.tag}, {len(selected)} Q, {time.perf_counter()-t0:.1f}s) ===")
    print(sdf[["risk_model", "mean_risk_clean", "mean_risk_corrupt", "risk_shift", "corruption_detect_auroc"]].to_string(index=False))
    print(pdf[["policy", "abstain_rate_corrupt", "halluc_rate_corrupt", "early_futility_rate", "slm_calls_corrupt", "input_tok_corrupt"]].to_string(index=False))

    generator.unload()
    cache.close()


if __name__ == "__main__":
    main()
