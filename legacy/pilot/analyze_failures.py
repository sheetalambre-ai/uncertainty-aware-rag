"""Structured failure-case extraction & targeted MiniCheck RQ2 cross-check for Pilot v2."""

from __future__ import annotations

import os
import time
from typing import Dict, List

import pandas as pd

from uncertainty_rag.cache import SQLiteCache
from uncertainty_rag.config import ExperimentConfig
from uncertainty_rag.pilot.data_pipeline import load_and_split_benchmark_corpus
from uncertainty_rag.grounding import MiniCheckEvaluator
from uncertainty_rag.pilot.nested import build_nested_context
from uncertainty_rag.retriever import HybridRetriever
from uncertainty_rag.token_util import set_tokenizer_for_model


def extract_failures(tag: str, results_dir: str = "results/pilot_v2", analysis_dir: str = "legacy/pilot/analysis/pilot_v2") -> pd.DataFrame:
    df = pd.read_csv(os.path.join(results_dir, f"nested_raw_{tag}.csv"))
    pol = pd.read_csv(os.path.join(results_dir, f"policies_test_{tag}.csv"))
    test = df[df["split"] == "test"].copy()
    max_d = int(test["depth_k"].max())

    rows: List[Dict] = []

    def _add(cat: str, sub: pd.DataFrame, note: str, limit: int = 8):
        for _, r in sub.head(limit).iterrows():
            rows.append({
                "tag": tag,
                "category": cat,
                "id": r["id"],
                "dataset": r["dataset"],
                "depth_k": int(r.get("depth_k", r.get("final_depth", 0))),
                "is_answerable": int(r["is_answerable"]),
                "abstained": int(r.get("abstained", r.get("final_abstained", 0))),
                "f1": round(float(r["f1"]), 3),
                "nli_max_entail": round(float(r.get("nli_max_entail", float("nan"))), 3),
                "gen_nll": round(float(r.get("gen_nll", float("nan"))), 3),
                "question": str(r.get("question", ""))[:140],
                "answer_primary": str(r.get("answer_primary", ""))[:80],
                "prediction": str(r.get("prediction", r.get("final_prediction", "")))[:80],
                "note": note,
            })

    # Cat 1: Adversarial distractor false-positive grounding (unanswerable, non-abstaining, NLI >= 0.5)
    c1 = test[(test["is_answerable"] == 0) & (test["abstained"] == 0) & (test["nli_max_entail"] >= 0.5)]
    _add("1_adversarial_fp_grounding", c1.drop_duplicates("id"), f"total_rows={len(c1)}, uniq_q={c1['id'].nunique()}")

    # Cat 2: NLI false-negative grounding (non-abstaining, correct f1>=0.5, NLI < 0.5)
    c2 = test[(test["abstained"] == 0) & (test["f1"] >= 0.5) & (test["nli_max_entail"] < 0.5)]
    _add("2_nli_fn_grounding", c2.drop_duplicates("id"), f"total_rows={len(c2)}, uniq_q={c2['id'].nunique()}")

    # Cat 3: True non-abstaining Parametric Lock-In (depth_idx>=1, non-abstaining, stable, ungrounded, wrong f1<0.5)
    c3 = test[(test["depth_idx"] >= 1) & (test["abstained"] == 0) & (test["stab_exact"].round() == 1) & (test["nli_max_entail"] < 0.5) & (test["f1"] < 0.5)]
    _add("3_true_lockin_candidate", c3.drop_duplicates("id"), f"total_rows={len(c3)}, uniq_q={c3['id'].nunique()}")

    # Cat 4: Premature early-stop regret (NCD-Gate stopped at k < max_d with f1 < 0.5 when a deeper k had f1 >= 0.5)
    ncd = pol[pol["policy"] == "NCD-Gate"].copy()
    best_deep = test.groupby("id")["f1"].max().to_dict()
    ncd["best_deep_f1"] = ncd["id"].map(best_deep)
    c4_ids = ncd[(ncd["final_depth"] < max_d) & (ncd["f1"] < 0.5) & (ncd["best_deep_f1"] >= 0.5)]["id"].tolist()
    c4 = ncd[ncd["id"].isin(c4_ids)].copy()
    q_lookup = test.drop_duplicates("id").set_index("id")
    c4["question"] = c4["id"].map(q_lookup["question"])
    c4["answer_primary"] = c4["id"].map(q_lookup["answer_primary"])
    _add("4_premature_early_stop_regret", c4, f"total_q={len(c4_ids)}")

    # Cat 5: CRC(0.20) over-abstention & accepted errors
    crc = pol[pol["policy"] == "NCD-Gate+ClusterCRC(0.20)"].copy()
    crc["question"] = crc["id"].map(q_lookup["question"])
    crc["answer_primary"] = crc["id"].map(q_lookup["answer_primary"])
    c5_over = crc[(crc["crc_abstained"] == 1) & (crc["raw_error"] == 0)]
    c5_acc_err = crc[(crc["crc_abstained"] == 0) & (crc["raw_error"] == 1)]
    _add("5a_crc_over_abstention", c5_over, f"total_q={len(c5_over)}", limit=5)
    _add("5b_crc_accepted_error", c5_acc_err, f"total_q={len(c5_acc_err)}", limit=5)

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(analysis_dir, f"failure_cases_{tag}.csv")
    out_df.to_csv(out_path, index=False)
    print(f"\n=== FAILURE CASE COUNTS ({tag}) ===")
    for cat, cnt_info in (
        ("1_adversarial_fp_grounding", f"{len(c1)} rows / {c1['id'].nunique()} uniq Q"),
        ("2_nli_fn_grounding", f"{len(c2)} rows / {c2['id'].nunique()} uniq Q"),
        ("3_true_lockin_candidate", f"{len(c3)} rows / {c3['id'].nunique()} uniq Q"),
        ("4_premature_early_stop_regret", f"{len(c4_ids)} uniq Q"),
        ("5a_crc_over_abstention", f"{len(c5_over)} uniq Q"),
        ("5b_crc_accepted_error", f"{len(c5_acc_err)} uniq Q"),
    ):
        print(f"  {cat:32s}: {cnt_info}")
    return out_df


def run_minicheck_rq2_crosscheck(n_sg_sample: int = 16) -> None:
    """Cross-check non-abstaining RQ2 Stable+Ungrounded vs Stable+Grounded + adversarial FP via MiniCheck."""
    t0 = time.perf_counter()
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    cfg = ExperimentConfig(seed=42, offline=True, max_context_words=320)
    set_tokenizer_for_model("google/flan-t5-base", offline=True)
    cache = SQLiteCache(cfg.cache_db_path)
    retriever = HybridRetriever(cfg, cache=cache)
    mc = MiniCheckEvaluator(cfg.minicheck_model, cfg, cache=cache)

    df = pd.read_csv("results/pilot_v2/nested_raw_flan_t5_pilot_v2.csv")
    test1 = df[(df["split"] == "test") & (df["depth_idx"] == 1) & (df["abstained"] == 0)].copy()
    su = test1[(test1["stab_exact"].round() == 1) & (test1["nli_max_entail"] < 0.5)].copy()
    sg = test1[(test1["stab_exact"].round() == 1) & (test1["nli_max_entail"] >= 0.5)].copy()
    # Prioritize ALL adversarial FP hallucinations inside sg + sample of rest
    sg_adv = sg[sg["is_answerable"] == 0]
    sg_rest = sg[sg["is_answerable"] == 1].head(max(0, n_sg_sample - len(sg_adv)))
    audit_df = pd.concat([su.assign(bucket="Stable+Ungrounded"), sg_adv.assign(bucket="Stable+Grounded_AdvFP"), sg_rest.assign(bucket="Stable+Grounded_Ans")], ignore_index=True)

    _, _, test_ex = load_and_split_benchmark_corpus(
        n_per_dataset=60, max_words=320, dev_frac=0.30, cal_frac=0.20, test_frac=0.50,
        seed=42, offline=True, embed_fn=retriever.embed_texts, cache=cache, embed_model_name=cfg.embed_model,
    )
    ex_map = {e["id"]: e for e in test_ex}
    items = []
    for _, r in audit_df.iterrows():
        ex = ex_map[r["id"]]
        pool = retriever.retrieve(ex["question"], ex["contexts"], seed=42, deterministic=True, use_full_passages=True)
        docs = build_nested_context(pool, depth_k=int(r["depth_k"]), max_context_tokens=384).passages
        items.append((pool.query, str(r["prediction"]), docs))

    print(f"\n[MiniCheck-RQ2] Cross-checking {len(items)} non-abstaining items...", flush=True)
    scores = mc.score_batch(items)
    audit_df["minicheck_support"] = scores
    audit_df["mc_supported"] = (audit_df["minicheck_support"] >= 0.5).astype(int)
    audit_df.to_csv("legacy/pilot/analysis/pilot_v2/rq2_minicheck_crosscheck_flan_t5_pilot_v2.csv", index=False)

    print(f"\n=== MINICHECK RQ2 CROSS-CHECK ({time.perf_counter()-t0:.1f}s) ===")
    sum_df = audit_df.groupby("bucket", as_index=False).agg(
        n=("id", "count"),
        mean_f1=("f1", "mean"),
        error_rate=("error", "mean"),
        mean_nli=("nli_max_entail", "mean"),
        mean_mc=("minicheck_support", "mean"),
        mc_support_rate=("mc_supported", "mean"),
    )
    print(sum_df.round(4).to_string(index=False))
    # Explicit NLI FN check inside Stable+Ungrounded
    su_mc = audit_df[audit_df["bucket"] == "Stable+Ungrounded"]
    nli_fn_mc = int(((su_mc["f1"] >= 0.5) & (su_mc["mc_supported"] == 1)).sum())
    true_lockin = int(((su_mc["f1"] < 0.5) & (su_mc["mc_supported"] == 0)).sum())
    print(f"  Stable+Ungrounded ({len(su_mc)}): NLI-FN confirmed by MiniCheck={nli_fn_mc}, Wrong+Ungrounded by BOTH={true_lockin}")
    cache.close()


if __name__ == "__main__":
    extract_failures("flan_t5_pilot_v2")
    extract_failures("qwen15b_pilot_v2")
    run_minicheck_rq2_crosscheck(n_sg_sample=16)
