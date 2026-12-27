"""End-to-end DC-UABA benchmark runner with strict pairing, caching, U_gen, U_grd, and MiniCheck.

Examples:
    python run_experiment.py --smoke
    python run_experiment.py --n-cal 50 --n-test 100 --budgets 128 192 256
    python run_experiment.py --model Qwen/Qwen2.5-1.5B-Instruct --n-cal 20 --n-test 40 --budgets 192
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from tqdm import tqdm

from uncertainty_rag.cache import SQLiteCache
from uncertainty_rag.pilot.calibration import (
    FEATURE_GROUPS,
    evaluate_crc_splits,
    evaluate_uq_predictions,
    fit_and_predict_risk,
    selective_risk_control_threshold,
)
from uncertainty_rag.config import ExperimentConfig, set_all_seeds
from uncertainty_rag.pilot.data_pipeline import apply_retrieval_corruption, load_all_datasets
from uncertainty_rag.generator import SLMGenerator
from uncertainty_rag.grounding import MiniCheckEvaluator, NLIGrounder
from uncertainty_rag.metrics import (
    attribution_token_precision,
    exact_match_score,
    f1_score,
    gold_mrr,
    gold_ndcg,
    gold_recall_at_k,
    is_abstention,
    multihop_title_recall,
    rouge_l_score,
)
from uncertainty_rag.retriever import HybridRetriever
from uncertainty_rag.pilot.selectors import run_selector
from uncertainty_rag.token_util import set_tokenizer_for_model


def _git_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def _evaluate_split(
    split_name: str,
    examples: Sequence[Dict[str, Any]],
    methods: Sequence[str],
    budgets: Sequence[int],
    retriever: HybridRetriever,
    generator: SLMGenerator,
    grounder: NLIGrounder,
    minicheck: Optional[MiniCheckEvaluator],
    cfg: ExperimentConfig,
    seed: int,
    drop_rate: float = 0.0,
    eval_nli_methods: Optional[Sequence[str]] = None,
    eval_minicheck_methods: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Run retrieval (shared pool), all selectors, batched generation, NLI grounding, and MiniCheck."""
    # Step 1: Retrieve shared CandidatePool per example
    pools = []
    for i, ex in enumerate(tqdm(examples, desc=f"[{split_name}] Retrieving")):
        pool = retriever.retrieve(
            query=ex["question"],
            contexts=ex["contexts"],
            seed=seed + i,
            deterministic=cfg.deterministic_retrieval,
        )
        pools.append(pool)

    # Step 2: Run all selectors on the exact same CandidatePool
    pending_rows: List[Dict[str, Any]] = []
    gen_inputs = []
    for budget in budgets:
        for method in methods:
            for ex, pool in zip(examples, pools):
                sel = run_selector(method, pool, base_budget=int(budget), cfg=cfg)
                qtype = ex.get("query_type", "factoid")
                gen_inputs.append((ex["question"], sel.selected_docs, qtype))
                pending_rows.append(
                    {
                        "split": split_name,
                        "id": ex["id"],
                        "dataset": ex["dataset"],
                        "query_type": qtype,
                        "is_answerable": int(ex["is_answerable"]),
                        "num_gold_present": int(ex.get("num_gold_present", 0)),
                        "drop_rate": float(drop_rate),
                        "model": generator.model_name,
                        "method": method,
                        "base_budget": int(budget),
                        "target_budget": int(sel.target_budget),
                        "used_tokens": int(sel.used_tokens),
                        "num_selected": int(len(sel.selected_docs)),
                        "num_candidates": int(len(pool)),
                        "budget_regime": str(sel.metadata.get("regime", "fixed")),
                        "budget_mult": float(sel.metadata.get("budget_mult", 1.0)),
                        "submodular_utility": float(sel.metadata.get("submodular_utility", np.nan)),
                        "retrieval_latency_ms": float(pool.retrieval_latency_ms),
                        "selection_latency_ms": float(sel.selection_latency_ms),
                        "question": ex["question"],
                        "answers": ex["answers"],
                        "gold_titles": ex.get("gold_titles", []),
                        "selected_docs": sel.selected_docs,
                        "selected_is_gold": sel.selected_is_gold,
                        "selected_titles": sel.selected_titles,
                        **pool.ret_features,
                    }
                )

    # Step 3: Batched SLM generation (deduplicated & SQLite-cached)
    print(f"[{split_name}] Generating {len(gen_inputs)} selector-query outputs with {generator.model_name}...")
    gen_t0 = time.perf_counter()
    gen_outputs = generator.generate_batch(gen_inputs)
    print(f"[{split_name}] Generation finished in {time.perf_counter() - gen_t0:.2f}s")

    # Step 4: Batched NLI grounding (U_grd) — optionally filtered to target methods
    grd_inputs = [
        (r["question"], g["prediction"], r["selected_docs"])
        for r, g in zip(pending_rows, gen_outputs)
    ]
    nli_allowed = set(eval_nli_methods) if eval_nli_methods is not None else None
    nli_indices = [
        i for i, r in enumerate(pending_rows) if nli_allowed is None or r["method"] in nli_allowed
    ]
    default_grd = {
        "nli_max_entail": float("nan"),
        "nli_full_entail": float("nan"),
        "nli_max_contra": float("nan"),
        "nli_mean_neutral": float("nan"),
        "nli_chunk_conflict": float("nan"),
        "span_grounding": float("nan"),
        "nli_latency_ms": 0.0,
    }
    grd_outputs: List[Dict[str, float]] = [dict(default_grd) for _ in pending_rows]
    if nli_indices:
        print(f"[{split_name}] Running DeBERTa NLI grounding (U_grd) on {len(nli_indices)}/{len(pending_rows)} rows...")
        nli_t0 = time.perf_counter()
        sub_grd = grounder.score_batch([grd_inputs[i] for i in nli_indices])
        for i, val in zip(nli_indices, sub_grd):
            grd_outputs[i] = val
        print(f"[{split_name}] NLI grounding finished in {time.perf_counter() - nli_t0:.2f}s")

    # Step 5: Independent MiniCheck faithfulness evaluation (optional / held-out)
    mc_scores: List[float] = [float("nan")] * len(pending_rows)
    if minicheck is not None:
        mc_allowed = set(eval_minicheck_methods) if eval_minicheck_methods is not None else None
        mc_indices = [
            i for i, r in enumerate(pending_rows) if mc_allowed is None or r["method"] in mc_allowed
        ]
        if mc_indices:
            print(f"[{split_name}] Running independent MiniCheck evaluator on {len(mc_indices)}/{len(pending_rows)} rows...")
            mc_t0 = time.perf_counter()
            sub_mc = minicheck.score_batch([grd_inputs[i] for i in mc_indices])
            for i, val in zip(mc_indices, sub_mc):
                mc_scores[i] = val
            print(f"[{split_name}] MiniCheck finished in {time.perf_counter() - mc_t0:.2f}s")

    # Step 6: Assemble flat records with true provenance metrics
    records: List[Dict[str, Any]] = []
    for row, g, grd, mc in zip(pending_rows, gen_outputs, grd_outputs, mc_scores):
        pred = g["prediction"]
        ans_list = row["answers"]
        is_ans = bool(row["is_answerable"])
        sel_docs = row["selected_docs"]
        sel_is_gold = row["selected_is_gold"]
        sel_titles = row["selected_titles"]
        gold_titles = row["gold_titles"]

        em = exact_match_score(pred, ans_list, is_answerable=is_ans)
        f1 = f1_score(pred, ans_list, is_answerable=is_ans)
        rl = rouge_l_score(pred, ans_list, is_answerable=is_ans)
        abstained = int(is_abstention(pred))
        hallucinated = int((not is_ans) and (not abstained))
        attr_prec = attribution_token_precision(pred, sel_docs)

        g_rec = gold_recall_at_k(sel_is_gold)
        g_mrr = gold_mrr(sel_is_gold)
        g_ndcg = gold_ndcg(sel_is_gold, num_gold_total=row["num_gold_present"] or None)
        mh_frac, mh_all = multihop_title_recall(sel_titles, gold_titles)

        used = max(int(row["used_tokens"]), 0)
        total_lat = (
            row["retrieval_latency_ms"]
            + row["selection_latency_ms"]
            + g["gen_latency_ms"]
            + grd["nli_latency_ms"]
        )

        rec = {
            "split": row["split"],
            "id": row["id"],
            "dataset": row["dataset"],
            "query_type": row["query_type"],
            "is_answerable": row["is_answerable"],
            "num_gold_present": row["num_gold_present"],
            "drop_rate": row["drop_rate"],
            "model": row["model"],
            "method": row["method"],
            "base_budget": row["base_budget"],
            "target_budget": row["target_budget"],
            "used_tokens": used,
            "num_selected": row["num_selected"],
            "num_candidates": row["num_candidates"],
            "budget_regime": row["budget_regime"],
            "budget_mult": row["budget_mult"],
            "submodular_utility": row["submodular_utility"],
            "question": row["question"],
            "answer_primary": ans_list[0] if ans_list else "",
            "prediction": pred,
            "em": float(em),
            "f1": float(f1),
            "rouge_l": float(rl),
            "correct": int(f1 >= cfg.f1_correct_threshold),
            "error": int(f1 < cfg.f1_correct_threshold),
            "loss_f1": float(1.0 - f1),
            "abstained": abstained,
            "hallucinated": hallucinated,
            "attribution_precision": float(attr_prec),
            "minicheck_support": float(mc),
            "gold_recall": float(g_rec),
            "gold_mrr": float(g_mrr),
            "gold_ndcg": float(g_ndcg),
            "multihop_frac_recall": float(mh_frac),
            "multihop_full_recall": float(mh_all),
            "f1_per_100tok": float(f1 * 100.0 / max(used, 1)),
            "retrieval_latency_ms": float(row["retrieval_latency_ms"]),
            "selection_latency_ms": float(row["selection_latency_ms"]),
            "gen_latency_ms": float(g["gen_latency_ms"]),
            "nli_latency_ms": float(grd["nli_latency_ms"]),
            "total_latency_ms": float(total_lat),
            "cache_hit": float(g.get("cache_hit", 0.0)),
            # U_ret features
            **{k: row[k] for k in row if k.startswith("ret_")},
            # U_gen features
            "gen_nll": float(g["gen_nll"]),
            "gen_token_entropy": float(g["gen_token_entropy"]),
            "gen_max_entropy": float(g["gen_max_entropy"]),
            "gen_min_prob": float(g["gen_min_prob"]),
            "gen_logit_margin": float(g["gen_logit_margin"]),
            "gen_num_tokens": float(g["gen_num_tokens"]),
            "gen_abstained": float(g["gen_abstained"]),
            # U_grd features
            "nli_max_entail": float(grd["nli_max_entail"]),
            "nli_full_entail": float(grd["nli_full_entail"]),
            "nli_max_contra": float(grd["nli_max_contra"]),
            "nli_mean_neutral": float(grd["nli_mean_neutral"]),
            "nli_chunk_conflict": float(grd["nli_chunk_conflict"]),
            "span_grounding": float(grd["span_grounding"]),
        }
        records.append(rec)

    return pd.DataFrame(records)


def run_benchmark(
    cfg: ExperimentConfig,
    model_name: str,
    n_cal: int,
    n_test: int,
    budgets: List[int],
    methods: List[str],
    output_dir: str,
    skip_minicheck: bool = False,
    run_corruption: bool = False,
    seed: int = 42,
    tag: str = "main",
    eval_nli_methods: Optional[Sequence[str]] = None,
    eval_minicheck_methods: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    t_start = time.perf_counter()
    set_all_seeds(seed)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(cfg.analysis_dir, exist_ok=True)

    # Canonical tokenizer alignment
    hf_ok = set_tokenizer_for_model(model_name, offline=cfg.offline)
    print(f"[Config] Model={model_name} | HF tokenizer loaded={hf_ok} | seed={seed}")
    print(f"[Config] Datasets: n_cal={n_cal}/ds, n_test={n_test}/ds | budgets={budgets} | methods={len(methods)}")

    cache = SQLiteCache(cfg.cache_db_path)
    retriever = HybridRetriever(cfg, cache=cache)
    generator = SLMGenerator(model_name, cfg, cache=cache)
    grounder = NLIGrounder(cfg.nli_model, cfg, cache=cache)
    minicheck = None if skip_minicheck else MiniCheckEvaluator(cfg.minicheck_model, cfg, cache=cache)

    # Load verified datasets (use BM25+dense hard negatives via cached bge-small-en-v1.5)
    cal_ex, test_ex = load_all_datasets(
        n_cal_per_dataset=n_cal,
        n_test_per_dataset=n_test,
        max_words=cfg.max_context_words,
        seed=seed,
        offline=cfg.offline,
        embed_fn=retriever.embed_texts,
        cache=cache,
        embed_model_name=cfg.embed_model,
    )
    print(f"[Data] Loaded cal={len(cal_ex)} | test={len(test_ex)}")

    # Evaluate calibration split on DC-UABA (and TopK) for UQ fitting without test leakage
    cal_methods = sorted(set(m for m in ("DC-UABA", "TopK") if m in methods) or {methods[0]})
    cal_df = _evaluate_split(
        "cal",
        cal_ex,
        cal_methods,
        [cfg.default_budget if cfg.default_budget in budgets else budgets[0]],
        retriever,
        generator,
        grounder,
        minicheck=None,  # MiniCheck only needed on test evaluations
        cfg=cfg,
        seed=seed,
        eval_nli_methods=eval_nli_methods,
    )
    test_df = _evaluate_split(
        "test",
        test_ex,
        methods,
        budgets,
        retriever,
        generator,
        grounder,
        minicheck=minicheck,
        cfg=cfg,
        seed=seed + 1000,
        eval_nli_methods=eval_nli_methods,
        eval_minicheck_methods=eval_minicheck_methods,
    )

    dfs = [cal_df, test_df]

    # Optional controlled retrieval-corruption stress test (0.5 and 1.0 drop rates)
    if run_corruption:
        corr_methods = [m for m in ("TopK", "DETR", "CAR", "UABA-Orig", "DC-UABA", "DC-UABA-FixedBudget", "DC-UABA-MonotonicBudget") if m in methods]
        corr_budget = cfg.default_budget if cfg.default_budget in budgets else budgets[0]
        for dr in (0.5, 1.0):
            corr_ex = apply_retrieval_corruption(test_ex, drop_rate=dr, seed=seed + int(dr * 100))
            c_df = _evaluate_split(
                f"corrupt_{int(dr * 100)}",
                corr_ex,
                corr_methods,
                [corr_budget],
                retriever,
                generator,
                grounder,
                minicheck=minicheck,
                cfg=cfg,
                seed=seed + 2000 + int(dr * 100),
                drop_rate=dr,
            )
            dfs.append(c_df)

    full_df = pd.concat(dfs, ignore_index=True)
    out_csv = os.path.join(output_dir, f"dc_uaba_{tag}.csv")
    full_df.to_csv(out_csv, index=False)
    print(f"[Saved] {out_csv} ({len(full_df)} rows)")

    # Quick calibration summary using strict cal -> test split (no leakage)
    cal_uaba = cal_df[cal_df["method"] == cal_methods[0]]
    test_uaba = test_df[
        (test_df["method"] == cal_methods[0])
        & (test_df["base_budget"] == (cfg.default_budget if cfg.default_budget in budgets else budgets[0]))
    ]
    if len(cal_uaba) >= 10 and len(test_uaba) >= 10:
        uq_rows = []
        for grp_name, cols in FEATURE_GROUPS.items():
            risks = fit_and_predict_risk(cal_uaba, test_uaba, cols, label_col="error", model_type="logreg", seed=seed)
            m = evaluate_uq_predictions(risks, test_uaba["error"].to_numpy())
            m["feature_group"] = grp_name
            m["model_type"] = "logreg"
            uq_rows.append(m)
        uq_df = pd.DataFrame(uq_rows)
        uq_path = os.path.join(cfg.analysis_dir, f"uq_quick_{tag}.csv")
        uq_df.to_csv(uq_path, index=False)
        print(f"\n[UQ Summary ({cal_methods[0]}, cal->test)]")
        print(uq_df[["feature_group", "auroc", "ece", "brier", "aurc", "e_aurc"]].round(4).to_string(index=False))

        # Split CRC check on Tri-Factor risks
        tf_risks = fit_and_predict_risk(cal_uaba, test_uaba, FEATURE_GROUPS["TriFactor"], label_col="error", model_type="logreg", seed=seed)
        if len(test_uaba) >= 20:
            crc_rows = evaluate_crc_splits(tf_risks, test_uaba["loss_f1"].to_numpy(), alphas=cfg.crc_alphas, n_splits=cfg.crc_n_splits, seed=seed)
            crc_df = pd.DataFrame(crc_rows)
            crc_df.to_csv(os.path.join(cfg.analysis_dir, f"crc_quick_{tag}.csv"), index=False)

        # SGR threshold sanity check
        _ = selective_risk_control_threshold(tf_risks, test_uaba["error"].to_numpy(), alpha_sel=0.15, delta=cfg.sgr_delta)

    # Save metadata
    meta = {
        "git_commit": _git_commit(),
        "tag": tag,
        "model": model_name,
        "n_cal_per_dataset": n_cal,
        "n_test_per_dataset": n_test,
        "budgets": budgets,
        "methods": methods,
        "run_corruption": run_corruption,
        "skip_minicheck": skip_minicheck,
        "seed": seed,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "cache_stats": cache.stats(),
        "config": cfg.to_dict(),
    }
    meta_path = os.path.join(output_dir, f"run_meta_{tag}.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    generator.unload()
    cache.close()
    print(f"\n[Done] Total elapsed: {meta['elapsed_sec']:.2f}s | Cache: {meta['cache_stats']}")
    return full_df


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DC-UABA Benchmark Runner")
    p.add_argument("--smoke", action="store_true", help="Fast 4/ds smoke benchmark across all selectors")
    p.add_argument("--n-cal", type=int, default=40)
    p.add_argument("--n-test", type=int, default=60)
    p.add_argument("--model", type=str, default="google/flan-t5-base")
    p.add_argument("--budgets", type=int, nargs="+", default=[128, 192, 256])
    p.add_argument("--methods", type=str, nargs="+", default=None)
    p.add_argument("--output-dir", type=str, default="results")
    p.add_argument("--skip-minicheck", action="store_true")
    p.add_argument("--run-corruption", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", type=str, default="main")
    p.add_argument("--online", action="store_true", help="Allow HF network access")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig(seed=args.seed, offline=not args.online, results_dir=args.output_dir)
    if args.smoke:
        n_cal, n_test = 4, 4
        budgets = [192]
        methods = args.methods or cfg.all_selectors
        tag = args.tag if args.tag != "main" else "smoke"
    else:
        n_cal, n_test = args.n_cal, args.n_test
        budgets = args.budgets
        methods = args.methods or cfg.all_selectors
        tag = args.tag

    run_benchmark(
        cfg=cfg,
        model_name=args.model,
        n_cal=n_cal,
        n_test=n_test,
        budgets=budgets,
        methods=methods,
        output_dir=args.output_dir,
        skip_minicheck=args.skip_minicheck,
        run_corruption=args.run_corruption,
        seed=args.seed,
        tag=tag,
    )


if __name__ == "__main__":
    main()
