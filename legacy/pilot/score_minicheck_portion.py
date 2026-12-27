"""Targeted non-truncating MiniCheck faithfulness check for key portion test policies.

Strictly held-out evaluator (`lytang/MiniCheck-DeBERTa-v3-Large`, MIT): NEVER used as a
feature inside NCD-Gate. Reuses cached full-passage retrieval pools and SQLite MiniCheck cache.
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Dict, List, Tuple

import pandas as pd

from uncertainty_rag.cache import SQLiteCache
from uncertainty_rag.config import ExperimentConfig
from uncertainty_rag.pilot.data_pipeline import (
    load_and_split_benchmark_corpus,
    load_benchmark_corpus,
    split_grouped_dev_cal_test,
)
from uncertainty_rag.grounding import MiniCheckEvaluator
from uncertainty_rag.pilot.nested import build_nested_context
from uncertainty_rag.retriever import HybridRetriever
from uncertainty_rag.pilot.selectors import run_selector
from uncertainty_rag.token_util import set_tokenizer_for_model

KEY_POLICIES = [
    "Fixed-k1",
    "TopK",
    "UABA-Orig",
    "Adaptive-k",
    "Confidence-Only Gate",
    "AB-RAG-TF",
    "AB-RAG (Learned)",
    "Sufficient-Context-Gate",
    "Axiomatic-UE Gate",
    "NCD-Gate",
    "NCD-Gate-3Action",
    "NCD-Gate+CRC(0.20)",
    "NCD-Gate+ClusterCRC(0.20)",
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", type=str, default="flan_t5_portion")
    p.add_argument("--model", type=str, default="google/flan-t5-base")
    p.add_argument("--n-per-dataset", type=int, default=30)
    p.add_argument("--max-context-tokens", type=int, default=512)
    p.add_argument("--results-dir", type=str, default="results")
    p.add_argument("--analysis-dir", type=str, default="legacy/pilot/analysis")
    p.add_argument("--split-mode", type=str, choices=("isolated", "legacy"), default="legacy")
    p.add_argument("--score-rq2", action="store_true", help="Also score RQ2 lock-in audit examples (depth_idx==1)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.makedirs(args.analysis_dir, exist_ok=True)
    t0 = time.perf_counter()

    cfg = ExperimentConfig(seed=args.seed, offline=True, max_context_words=320)
    cfg.max_budget = max(cfg.max_budget, int(args.max_context_tokens))
    set_tokenizer_for_model(args.model, offline=True)
    cache = SQLiteCache(cfg.cache_db_path)
    retriever = HybridRetriever(cfg, cache=cache)
    mc = MiniCheckEvaluator(cfg.minicheck_model, cfg, cache=cache)

    pol_df = pd.read_csv(os.path.join(args.results_dir, f"policies_test_{args.tag}.csv"))
    pol_df = pol_df[pol_df["policy"].isin(KEY_POLICIES)].copy()

    if args.split_mode == "isolated":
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
    else:
        corpus = load_benchmark_corpus(
            n_per_dataset=args.n_per_dataset,
            max_words=320,
            seed=args.seed,
            offline=True,
            embed_fn=retriever.embed_texts,
            cache=cache,
            embed_model_name=cfg.embed_model,
        )
        _, _, test_ex = split_grouped_dev_cal_test(corpus, dev_frac=0.30, cal_frac=0.20, test_frac=0.50, seed=args.seed)
    pools = {
        ex["id"]: retriever.retrieve(ex["question"], ex["contexts"], seed=args.seed, deterministic=True, use_full_passages=True)
        for ex in test_ex
    }

    items: List[Tuple[str, str, List[str]]] = []
    meta_rows: List[Dict] = []
    for _, row in pol_df.iterrows():
        pool = pools[row["id"]]
        pol = row["policy"]
        if pol in ("TopK", "UABA-Orig"):
            docs = run_selector(pol, pool, base_budget=args.max_context_tokens, cfg=cfg).selected_docs
        else:
            docs = build_nested_context(pool, depth_k=int(row["final_depth"]), max_context_tokens=args.max_context_tokens).passages
        pred = str(row["final_prediction"])
        items.append((pool.query, pred, docs))
        meta_rows.append(
            {
                "policy": pol,
                "id": row["id"],
                "dataset": row["dataset"],
                "is_answerable": int(row["is_answerable"]),
                "final_abstained": int(row["final_abstained"]),
                "f1": float(row["f1"]),
            }
        )

    print(f"[MiniCheck] Scoring {len(items)} policy-query outputs (deduplicated & non-truncating)...", flush=True)
    scores = mc.score_batch(items)
    for m, s in zip(meta_rows, scores):
        m["minicheck_support"] = float(s)

    out_df = pd.DataFrame(meta_rows)
    summary = out_df.groupby("policy", as_index=False).agg(
        n=("id", "count"),
        n_accepted=("final_abstained", lambda s: int((s == 0).sum())),
        coverage=("final_abstained", lambda s: float(1.0 - s.mean())),
        mean_minicheck=("minicheck_support", "mean"),
        mc_on_accepted=("minicheck_support", lambda s: float(s[out_df.loc[s.index, "final_abstained"] == 0].mean()) if (out_df.loc[s.index, "final_abstained"] == 0).any() else float("nan")),
        mc_answerable=("minicheck_support", lambda s: float(s[out_df.loc[s.index, "is_answerable"] == 1].mean()) if (out_df.loc[s.index, "is_answerable"] == 1).any() else float("nan")),
        mc_unanswerable=("minicheck_support", lambda s: float(s[out_df.loc[s.index, "is_answerable"] == 0].mean()) if (out_df.loc[s.index, "is_answerable"] == 0).any() else float("nan")),
        f1=("f1", "mean"),
    )
    out_path = os.path.join(args.analysis_dir, f"minicheck_portion_{args.tag}.csv")
    summary.to_csv(out_path, index=False)
    print(f"\n=== TARGETED MINICHECK GROUNDING ({args.tag}, {time.perf_counter()-t0:.1f}s) ===")
    print(summary.round(4).to_string(index=False))

    # Optional independent MiniCheck scoring for RQ2 Stable+Ungrounded vs Stable+Grounded audit
    rq2_path = os.path.join(args.analysis_dir, f"rq2_lockin_audit_{args.tag}.csv")
    if args.score_rq2 and os.path.exists(rq2_path):
        rq2_df = pd.read_csv(rq2_path)
        rq2_items = []
        for _, row in rq2_df.iterrows():
            pool = pools[row["id"]]
            docs = build_nested_context(pool, depth_k=int(row["depth_k"]), max_context_tokens=args.max_context_tokens).passages
            rq2_items.append((pool.query, str(row["prediction"]), docs))
        print(f"\n[MiniCheck-RQ2] Scoring {len(rq2_items)} Stable transition examples...", flush=True)
        rq2_scores = mc.score_batch(rq2_items)
        rq2_df["minicheck_support"] = rq2_scores
        rq2_df.to_csv(rq2_path, index=False)
        rq2_sum = rq2_df.groupby("stability_regime", as_index=False).agg(
            n=("id", "count"),
            mean_f1=("f1", "mean"),
            error_rate=("error", "mean"),
            unanswerable_rate=("is_answerable", lambda s: float(1.0 - s.mean())),
            mean_nli_entail=("nli_max_entail", "mean"),
            mean_minicheck=("minicheck_support", "mean"),
            mc_supported_rate=("minicheck_support", lambda s: float((s >= 0.5).mean())),
        )
        rq2_sum.to_csv(os.path.join(args.analysis_dir, f"rq2_minicheck_summary_{args.tag}.csv"), index=False)
        print("\n=== RQ2 MINICHECK AUDIT (depth_idx==1) ===")
        print(rq2_sum.round(4).to_string(index=False))

    cache.close()


if __name__ == "__main__":
    main()
