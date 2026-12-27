"""Truly nested full-passage RAG benchmark runner (zero leakage, exact cost accounting).

Runs:
  1. Audited, full-passage dataset loaders (4 verified permissive-license datasets)
  2. Strict grouped dev / cal / test split (`group_key`: article title for SQuAD v2, id otherwise)
  3. Full-passage BM25 + dense + cross-encoder reranking (cached in SQLite)
  4. Truly nested prompts across `depths` (preserving higher-ranked passages verbatim;
     trimming only the last included passage) + fresh model outputs with exact input & generated tokens
  5. Single-pass `TopK` and `UABA-Orig` baselines on the EXACT same questions, generator, and prompt budget
  6. DeBERTa NLI grounding (`U_grd`) and fixed non-truncating independent `MiniCheck-DeBERTa-v3-Large`
  7. Policy evaluation with strict `GroupKFold` dev tuning, cal-only CRC calibration, single held-out test run:
       Fixed-k*, TopK, UABA-Orig, Adaptive-k, Confidence-Only Gate, AB-RAG, NCD-Gate, NCD-Gate+CRC,
       plus 4 feature-removal ablations (NoStability, NoTokenConf, NoGrounding, NoRetScore)
  8. Full reporting: QA F1/EM/ROUGE-L, retrieval recall/MRR/NDCG/multi-hop, MiniCheck grounding,
     abstention & coverage, calibration (ECE, adaptive-ECE, Brier, AUROC, AUPRC), risk-coverage (AURC, E-AURC),
     latency, cumulative input/generated tokens & model calls, and cluster-level paired significance tests
     with Holm-Bonferroni correction.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from scipy.stats import fisher_exact

from uncertainty_rag.cache import SQLiteCache
from uncertainty_rag.pilot.calibration import evaluate_uq_predictions
from uncertainty_rag.config import ExperimentConfig, set_all_seeds
from uncertainty_rag.pilot.data_pipeline import (
    load_and_split_benchmark_corpus,
    load_benchmark_corpus,
    split_grouped_dev_cal_test,
    validate_dataset_integrity,
    validate_zero_split_leakage,
)
from uncertainty_rag.generator import SLMGenerator
from uncertainty_rag.grounding import MiniCheckEvaluator, NLIGrounder
from uncertainty_rag.metrics import (
    aurc_score,
    cluster_paired_comparison,
    exact_match_score,
    f1_score,
    gold_mrr,
    gold_ndcg,
    gold_recall_at_k,
    holm_bonferroni_adjust,
    is_abstention,
    multihop_title_recall,
    rouge_l_score,
)
from uncertainty_rag.pilot.nested import build_nested_context, compute_cross_depth_stability
from uncertainty_rag.pilot.policies import (
    POLICY_FEATURE_SETS,
    compute_ab_rag_training_free_risk,
    compute_axiomatic_calibrated_risk,
    fit_depth_risk_model,
    predict_depth_risk,
    run_all_policies,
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


def _summarize_policies(policy_df: pd.DataFrame) -> pd.DataFrame:
    cols = {
        "f1": "mean",
        "f1_context_faithful": "mean",
        "em": "mean",
        "rouge_l": "mean",
        "minicheck_support": "mean",
        "minicheck_accepted_only": "mean",
        "gold_recall": "mean",
        "gold_mrr": "mean",
        "gold_ndcg": "mean",
        "multihop_full_recall": "mean",
        "final_abstained": "mean",
        "crc_abstained": "mean",
        "hallucinated": "mean",
        "unsupported_answer": "mean",
        "final_depth": "mean",
        "final_context_tokens": "mean",
        "slm_calls": "mean",
        "nli_calls": "mean",
        "input_tokens_total": "mean",
        "generated_tokens_total": "mean",
        "total_latency_ms": "mean",
    }
    present = {k: v for k, v in cols.items() if k in policy_df.columns}
    summary = policy_df.groupby("policy", as_index=False).agg(present)
    summary["coverage"] = 1.0 - summary["final_abstained"]
    ans_f1 = policy_df[policy_df["is_answerable"] == 1].groupby("policy")["f1"].mean().rename("f1_answerable")
    unans_f1 = policy_df[policy_df["is_answerable"] == 0].groupby("policy")["f1"].mean().rename("f1_unanswerable")
    unans_hall = policy_df[policy_df["is_answerable"] == 0].groupby("policy")["hallucinated"].mean().rename("halluc_unanswerable")
    suff_f1 = policy_df[policy_df["evidence_sufficient"] == 1].groupby("policy")["f1"].mean().rename("f1_sufficient")
    insuff_f1 = policy_df[policy_df["evidence_sufficient"] == 0].groupby("policy")["f1"].mean().rename("f1_insufficient")
    summary = (
        summary.merge(ans_f1, on="policy", how="left")
        .merge(unans_f1, on="policy", how="left")
        .merge(unans_hall, on="policy", how="left")
        .merge(suff_f1, on="policy", how="left")
        .merge(insuff_f1, on="policy", how="left")
    )
    return summary.sort_values("f1", ascending=False).reset_index(drop=True)


def _compute_paired_tests(policy_df: pd.DataFrame, ref: str = "NCD-Gate") -> pd.DataFrame:
    if ref not in policy_df["policy"].unique():
        return pd.DataFrame()
    ref_df = policy_df[policy_df["policy"] == ref].set_index("id")
    metrics = [
        m
        for m in ("f1", "em", "input_tokens_total", "generated_tokens_total", "slm_calls", "total_latency_ms", "minicheck_support", "hallucinated")
        if m in policy_df.columns
    ]
    others = sorted(p for p in policy_df["policy"].unique() if p != ref)
    rows: List[Dict[str, Any]] = []
    for metric in metrics:
        group: List[Dict[str, Any]] = []
        pw_list, pp_list = [], []
        for other in others:
            oth_df = policy_df[policy_df["policy"] == other].set_index("id")
            common = ref_df.index.intersection(oth_df.index)
            if len(common) < 3:
                continue
            res = cluster_paired_comparison(
                ref_df.loc[common, metric],
                oth_df.loc[common, metric],
                ref_df.loc[common, "group_key"],
                n_boot=1000,
                n_perm=2000,
            )
            res.update({"metric": metric, "policy": ref, "baseline": other})
            group.append(res)
            pw_list.append(res["p_wilcoxon"])
            pp_list.append(res["p_permutation"])
        adj_w = holm_bonferroni_adjust(pw_list)
        adj_p = holm_bonferroni_adjust(pp_list)
        for r, aw, ap in zip(group, adj_w, adj_p):
            r["p_wilcoxon_holm"] = aw
            r["p_perm_holm"] = ap
            rows.append(r)
    return pd.DataFrame(rows)


def _compute_stability_diagnostics(nested_df: pd.DataFrame) -> pd.DataFrame:
    """Stratify fresh test nested transitions (depth_idx >= 1) into 4 causal stability x grounding regimes."""
    sub = nested_df[(nested_df["split"] == "test") & (nested_df["depth_idx"] >= 1)].copy()
    if len(sub) == 0:
        return pd.DataFrame()
    regimes = []
    for _, r in sub.iterrows():
        abstained = int(round(float(r.get("abstained", 0)))) == 1
        if abstained:
            regimes.append("Abstained")
            continue
        stable = int(round(float(r.get("stab_exact", 0.0)))) == 1
        grounded = float(r.get("nli_max_entail", 0.0)) >= 0.5
        if stable and grounded:
            regimes.append("Stable + Grounded")
        elif stable and not grounded:
            regimes.append("Stable + Ungrounded")
        elif (not stable) and grounded:
            regimes.append("Flipped + Grounded")
        else:
            regimes.append("Flipped + Ungrounded")
    sub["stability_regime"] = regimes
    sub["unanswerable"] = 1 - sub["is_answerable"]
    out_rows: List[pd.DataFrame] = []
    for slice_name, s_df in (
        ("all_transitions", sub),
        ("first_transition", sub[sub["depth_idx"] == 1]),
    ):
        if len(s_df) == 0:
            continue
        agg = (
            s_df.groupby("stability_regime", as_index=False)
            .agg(
                count=("id", "count"),
                mean_f1=("f1", "mean"),
                mean_em=("em", "mean"),
                error_rate=("error", "mean"),
                nli_false_neg_rate=("error", lambda s: float(np.mean(1.0 - s))),
                unanswerable_rate=("unanswerable", "mean"),
                hallucination_rate=("hallucinated", "mean"),
                mean_minicheck=("minicheck_support", "mean"),
                mean_nli_entail=("nli_max_entail", "mean"),
                mean_gen_nll=("gen_nll", "mean"),
            )
            .sort_values("error_rate")
            .reset_index(drop=True)
        )
        agg.insert(0, "transition_slice", slice_name)
        out_rows.append(agg)
    return pd.concat(out_rows, ignore_index=True) if out_rows else pd.DataFrame()


def _compute_rq2_tests_and_examples(nested_df: pd.DataFrame, seed: int = 42) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Formal statistical audit of RQ2 ('Parametric Lock-In': Stable+Ungrounded vs Stable+Grounded)."""
    sub = nested_df[(nested_df["split"] == "test") & (nested_df["depth_idx"] >= 1)].copy()
    if len(sub) == 0:
        return {}, pd.DataFrame()
    stable = sub["stab_exact"].round().astype(int) == 1
    grounded = sub["nli_max_entail"].astype(float) >= 0.5
    abstained_mask = sub["abstained"].round().astype(int) == 1
    sub["stability_regime"] = np.where(
        abstained_mask,
        "Abstained",
        np.where(
            stable & grounded,
            "Stable + Grounded",
            np.where(stable & ~grounded, "Stable + Ungrounded", np.where(~stable & grounded, "Flipped + Grounded", "Flipped + Ungrounded")),
        ),
    )
    sub["unanswerable"] = 1 - sub["is_answerable"]

    def _fisher_compare(df_slice: pd.DataFrame, col: str) -> Dict[str, Any]:
        su = df_slice[df_slice["stability_regime"] == "Stable + Ungrounded"][col].astype(int)
        sg = df_slice[df_slice["stability_regime"] == "Stable + Grounded"][col].astype(int)
        if len(su) == 0 or len(sg) == 0:
            return {"n_su": int(len(su)), "n_sg": int(len(sg)), "rate_su": float("nan"), "rate_sg": float("nan"), "odds_ratio": float("nan"), "p_fisher": float("nan")}
        a, b = int(su.sum()), int(len(su) - su.sum())
        c, d = int(sg.sum()), int(len(sg) - sg.sum())
        or_val, p_val = fisher_exact([[a, b], [c, d]], alternative="two-sided")
        return {
            "n_su": int(len(su)),
            "n_sg": int(len(sg)),
            "rate_su": float(su.mean()),
            "rate_sg": float(sg.mean()),
            "diff_su_minus_sg": float(su.mean() - sg.mean()),
            "odds_ratio": float(or_val) if np.isfinite(or_val) else None,
            "p_fisher": float(p_val),
        }

    def _cluster_perm_compare(df_slice: pd.DataFrame, col: str, n_perm: int = 5000) -> Dict[str, Any]:
        su = df_slice[df_slice["stability_regime"] == "Stable + Ungrounded"].groupby("group_key")[col].mean()
        sg = df_slice[df_slice["stability_regime"] == "Stable + Grounded"].groupby("group_key")[col].mean()
        if len(su) < 2 or len(sg) < 2:
            return {"n_clusters_su": int(len(su)), "n_clusters_sg": int(len(sg)), "p_perm": float("nan")}
        x = su.to_numpy(dtype=np.float64)
        y = sg.to_numpy(dtype=np.float64)
        obs = abs(float(x.mean() - y.mean()))
        pooled = np.concatenate([x, y])
        n_x = len(x)
        rng = np.random.default_rng(seed)
        hits = 0
        for _ in range(n_perm):
            perm = rng.permutation(pooled)
            if abs(float(perm[:n_x].mean() - perm[n_x:].mean())) >= obs - 1e-12:
                hits += 1
        return {
            "n_clusters_su": int(n_x),
            "n_clusters_sg": int(len(y)),
            "cluster_mean_su": float(x.mean()),
            "cluster_mean_sg": float(y.mean()),
            "diff_su_minus_sg": float(x.mean() - y.mean()),
            "p_perm": float((hits + 1) / (n_perm + 1)),
        }

    first = sub[sub["depth_idx"] == 1].copy()
    tests = {
        "first_transition_fisher": {
            "error": _fisher_compare(first, "error"),
            "unanswerable": _fisher_compare(first, "unanswerable"),
            "hallucinated": _fisher_compare(first, "hallucinated"),
        },
        "all_transitions_cluster_perm": {
            "error": _cluster_perm_compare(sub, "error"),
            "unanswerable": _cluster_perm_compare(sub, "unanswerable"),
            "hallucinated": _cluster_perm_compare(sub, "hallucinated"),
        },
        "nli_false_neg_rate_stable_ungrounded_all": float((sub[sub["stability_regime"] == "Stable + Ungrounded"]["f1"] >= 0.5).mean())
        if (sub["stability_regime"] == "Stable + Ungrounded").any()
        else float("nan"),
        "nli_false_neg_rate_stable_ungrounded_first": float((first[first["stability_regime"] == "Stable + Ungrounded"]["f1"] >= 0.5).mean())
        if (first["stability_regime"] == "Stable + Ungrounded").any()
        else float("nan"),
    }

    keep_cols = [
        c
        for c in (
            "id", "group_key", "dataset", "depth_k", "depth_idx", "stability_regime",
            "question", "answer_primary", "prediction", "f1", "em", "error",
            "is_answerable", "abstained", "hallucinated",
            "nli_max_entail", "nli_max_contra", "span_grounding", "minicheck_support", "gen_nll",
        )
        if c in first.columns
    ]
    examples = first[first["stability_regime"].isin(["Stable + Ungrounded", "Stable + Grounded"])][keep_cols].copy()
    examples = examples.sort_values(["stability_regime", "error", "nli_max_entail"], ascending=[True, False, True]).reset_index(drop=True)
    return tests, examples


def _fast_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Fast tie-aware Mann-Whitney AUROC using scipy rankdata (~10x faster than sklearn in bootstraps)."""
    from scipy.stats import rankdata

    pos = y_true == 1
    n_pos = int(pos.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _cluster_bootstrap_delta_uq(
    y_true: np.ndarray,
    r_cand: np.ndarray,
    r_ref: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Cluster-resampled paired bootstrap 95% CIs for (cand - ref) AUROC and AURC."""
    uniq = sorted(set(clusters.tolist()))
    if len(uniq) < 3 or len(np.unique(y_true)) < 2:
        return {
            "delta_auroc_vs_ncd": float("nan"),
            "delta_auroc_ci_lo": float("nan"),
            "delta_auroc_ci_hi": float("nan"),
            "delta_aurc_vs_ncd": float("nan"),
            "delta_aurc_ci_lo": float("nan"),
            "delta_aurc_ci_hi": float("nan"),
        }
    c_to_idx = {c: np.where(clusters == c)[0] for c in uniq}
    d_auroc_obs = _fast_auroc(y_true, r_cand) - _fast_auroc(y_true, r_ref)
    d_aurc_obs = aurc_score(r_cand, y_true) - aurc_score(r_ref, y_true)
    rng = np.random.default_rng(seed)
    d_aurocs, d_aurcs = [], []
    n_u = len(uniq)
    for _ in range(n_boot):
        pick = rng.integers(0, n_u, size=n_u)
        idx = np.concatenate([c_to_idx[uniq[int(j)]] for j in pick])
        yb = y_true[idx]
        if len(np.unique(yb)) < 2:
            continue
        d_aurocs.append(_fast_auroc(yb, r_cand[idx]) - _fast_auroc(yb, r_ref[idx]))
        d_aurcs.append(aurc_score(r_cand[idx], yb) - aurc_score(r_ref[idx], yb))
    return {
        "delta_auroc_vs_ncd": float(d_auroc_obs),
        "delta_auroc_ci_lo": float(np.quantile(d_aurocs, 0.025)) if d_aurocs else float("nan"),
        "delta_auroc_ci_hi": float(np.quantile(d_aurocs, 0.975)) if d_aurocs else float("nan"),
        "delta_aurc_vs_ncd": float(d_aurc_obs),
        "delta_aurc_ci_lo": float(np.quantile(d_aurcs, 0.025)) if d_aurcs else float("nan"),
        "delta_aurc_ci_hi": float(np.quantile(d_aurcs, 0.975)) if d_aurcs else float("nan"),
    }


def _evaluate_depth_calibration(nested_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Compare single-depth & trajectory UQ risk models strictly dev -> test with cluster bootstrap CIs."""
    dev = nested_df[nested_df["split"] == "dev"].copy()
    test = nested_df[nested_df["split"] == "test"].copy()
    rows: List[Dict[str, Any]] = []
    for subset_name, d_mask in [("all_depths", np.ones(len(test), dtype=bool)), ("depth_gt1", test["depth_idx"].to_numpy() > 0)]:
        te = test.loc[d_mask]
        if len(te) < 10:
            continue
        y_te = te["error"].to_numpy()
        cl_te = te["group_key"].astype(str).to_numpy()
        preds_map: Dict[str, np.ndarray] = {
            "Confidence-Only (exp(-NLL))": 1.0 - np.exp(-np.clip(te["gen_nll"].to_numpy(dtype=np.float64), 0.0, 20.0)),
            "AB-RAG-TF": compute_ab_rag_training_free_risk(te),
            "Axiomatic-UE": compute_axiomatic_calibrated_risk(te),
        }
        selected_c_map: Dict[str, str] = {
            "Confidence-Only (exp(-NLL))": "training_free",
            "AB-RAG-TF": "training_free",
            "Axiomatic-UE": "training_free",
        }
        for pname, cols in POLICY_FEATURE_SETS.items():
            use_stab = "stab_exact" in cols
            bundle, _ = fit_depth_risk_model(dev, cols, use_stability=use_stab, c_val=None, seed=seed)
            preds_map[pname] = predict_depth_risk(te, bundle)
            if bundle["mode"] == "split_depth":
                selected_c_map[pname] = f"c0={bundle['selected_c0']},c1={bundle['selected_c1']}"
            else:
                selected_c_map[pname] = f"c={bundle['selected_c']}"

        r_ncd = preds_map["NCD-Gate"]
        for mname, r_vec in preds_map.items():
            m = evaluate_uq_predictions(r_vec, y_te)
            if mname == "NCD-Gate":
                ci = {
                    "delta_auroc_vs_ncd": 0.0,
                    "delta_auroc_ci_lo": 0.0,
                    "delta_auroc_ci_hi": 0.0,
                    "delta_aurc_vs_ncd": 0.0,
                    "delta_aurc_ci_lo": 0.0,
                    "delta_aurc_ci_hi": 0.0,
                }
            else:
                ci = _cluster_bootstrap_delta_uq(y_te, r_vec, r_ncd, cl_te, n_boot=1000, seed=seed)
            m.update(ci)
            m.update({
                "model_name": mname,
                "subset": subset_name,
                "n_test": int(len(te)),
                "n_clusters": int(len(set(cl_te.tolist()))),
                "selected_c": selected_c_map.get(mname, ""),
            })
            rows.append(m)
    return pd.DataFrame(rows)


def _build_records_from_outputs(
    pending: List[Dict[str, Any]],
    gen_outs: List[Dict[str, Any]],
    grd_outs: List[Dict[str, float]],
    mc_scores: List[float],
    cfg: ExperimentConfig,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for p, g, grd, mc in zip(pending, gen_outs, grd_outs, mc_scores):
        pred = g["prediction"]
        ans_list = p["answers"]
        is_ans = bool(p["is_answerable"])
        em = exact_match_score(pred, ans_list, is_answerable=is_ans)
        f1 = f1_score(pred, ans_list, is_answerable=is_ans)
        rl = rouge_l_score(pred, ans_list, is_answerable=is_ans)
        abstained = int(is_abstention(pred))
        halluc = int((not is_ans) and (not abstained))
        g_rec = gold_recall_at_k(p["is_supporting"])
        g_mrr = gold_mrr(p["is_supporting"])
        g_ndcg = gold_ndcg(p["is_supporting"], num_gold_total=p["num_supporting_present"] or None)
        mh_frac, mh_all = multihop_title_recall(p["titles"], p["supporting_titles"])
        records.append(
            {
                "split": p["split"],
                "id": p["id"],
                "group_key": p["group_key"],
                "dataset": p["dataset"],
                "query_type": p["query_type"],
                "is_answerable": int(is_ans),
                "evidence_sufficient": int(p["evidence_sufficient"]),
                "num_supporting_present": int(p["num_supporting_present"]),
                "depth_k": int(p["depth_k"]),
                "depth_idx": int(p["depth_idx"]),
                "num_selected": int(len(p["passages"])),
                "context_tokens": int(p["context_tokens"]),
                "trimmed_last": int(p.get("trimmed_last", False)),
                "question": p["question"],
                "answer_primary": ans_list[0] if ans_list else "",
                "prediction": pred,
                "em": float(em),
                "f1": float(f1),
                "rouge_l": float(rl),
                "error": int(f1 < cfg.f1_correct_threshold),
                "loss_f1": float(1.0 - f1),
                "abstained": abstained,
                "hallucinated": halluc,
                "gold_recall": float(g_rec),
                "gold_mrr": float(g_mrr),
                "gold_ndcg": float(g_ndcg),
                "multihop_frac_recall": float(mh_frac),
                "multihop_full_recall": float(mh_all),
                "minicheck_support": float(mc),
                "input_tokens": int(g["input_tokens"]),
                "generated_tokens": int(g["generated_tokens"]),
                "retrieval_latency_ms": float(p["retrieval_latency_ms"]),
                "selection_latency_ms": float(p.get("selection_latency_ms", 0.0)),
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
            }
        )
    return records


def run_nested_experiment(
    model_name: str,
    n_per_dataset: int,
    depths: List[int],
    max_context_tokens: int,
    output_dir: str,
    analysis_dir: str,
    tag: str,
    seed: int = 42,
    cost_penalty: float = 0.025,
    skip_minicheck: bool = False,
    split_mode: str = "isolated",
    re_eval_only: bool = False,
) -> None:
    t0 = time.perf_counter()
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(analysis_dir, exist_ok=True)
    set_all_seeds(seed)
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"

    cfg = ExperimentConfig(seed=seed, offline=True, max_context_words=320, results_dir=output_dir, analysis_dir=analysis_dir)
    cfg.max_budget = max(cfg.max_budget, int(max_context_tokens))
    sorted_depths = sorted(int(d) for d in depths)

    nested_csv = os.path.join(output_dir, f"nested_raw_{tag}.csv")
    topk_csv = os.path.join(output_dir, f"single_topk_{tag}.csv")
    uaba_csv = os.path.join(output_dir, f"single_uaba_{tag}.csv")
    splits_path = os.path.join(output_dir, f"splits_{tag}.json")

    if re_eval_only:
        print(f"[Re-Eval] Loading existing raw outputs for tag={tag} from {output_dir}/")
        nested_df = pd.read_csv(nested_csv)
        # Deterministically backfill causal interaction features if absent
        if "stab_x_entail" not in nested_df.columns:
            has_prev = (nested_df["depth_idx"].to_numpy() > 0).astype(np.float64)
            exact = np.nan_to_num(nested_df["stab_exact"].to_numpy(dtype=np.float64), nan=0.0)
            entail = np.clip(np.nan_to_num(nested_df["nli_max_entail"].to_numpy(dtype=np.float64), nan=0.0), 0.0, 1.0)
            not_abs = 1.0 - nested_df["abstained"].to_numpy(dtype=np.float64)
            nested_df["stab_x_entail"] = has_prev * exact * entail * not_abs
            nested_df["stab_x_ungrounded"] = has_prev * exact * (1.0 - entail) * not_abs
            nested_df["flipped_x_ungrounded"] = has_prev * (1.0 - exact) * (1.0 - entail) * not_abs
            if "pilot_v2" in output_dir:
                nested_df.to_csv(nested_csv, index=False)
                print(f"[Re-Eval] Backfilled 3 interaction columns into {nested_csv}")
        topk_df = pd.read_csv(topk_csv) if os.path.exists(topk_csv) else pd.DataFrame()
        uaba_df = pd.read_csv(uaba_csv) if os.path.exists(uaba_csv) else pd.DataFrame()
        n_dev = int((nested_df["split"] == "dev").groupby(nested_df["id"]).any().sum())
        n_cal = int((nested_df["split"] == "cal").groupby(nested_df["id"]).any().sum())
        n_test = int((nested_df["split"] == "test").groupby(nested_df["id"]).any().sum())
        dev_ex = [None] * n_dev
        cal_ex = [None] * n_cal
        test_ex = [None] * n_test
        leakage_audit: Dict[str, Any] = {}
        if os.path.exists(splits_path):
            with open(splits_path, "r", encoding="utf-8") as sf:
                leakage_audit = json.load(sf).get("leakage_audit", {})
        cache = None
        generator = None
    else:
        hf_ok = set_tokenizer_for_model(model_name, offline=True)
        print(f"[Nested] Model={model_name} | HF tokenizer={hf_ok} | n_per_ds={n_per_dataset} | depths={depths} | max_ctx_tok={max_context_tokens} | split_mode={split_mode}")

        cache = SQLiteCache(cfg.cache_db_path)
        retriever = HybridRetriever(cfg, cache=cache)
        generator = SLMGenerator(model_name, cfg, cache=cache)
        grounder = NLIGrounder(cfg.nli_model, cfg, cache=cache)
        minicheck = None if skip_minicheck else MiniCheckEvaluator(cfg.minicheck_model, cfg, cache=cache)

        # 1. Load & validate all 4 datasets with full passages + strict split isolation
        leakage_audit = {}
        if split_mode == "isolated":
            dev_ex, cal_ex, test_ex = load_and_split_benchmark_corpus(
                n_per_dataset=n_per_dataset,
                max_words=320,
                dev_frac=0.30,
                cal_frac=0.20,
                test_frac=0.50,
                seed=seed,
                offline=True,
                embed_fn=retriever.embed_texts,
                cache=cache,
                embed_model_name=cfg.embed_model,
            )
            corpus = dev_ex + cal_ex + test_ex
            leakage_audit = validate_zero_split_leakage(dev_ex, cal_ex, test_ex)
        else:
            corpus = load_benchmark_corpus(
                n_per_dataset=n_per_dataset,
                max_words=320,
                seed=seed,
                offline=True,
                embed_fn=retriever.embed_texts,
                cache=cache,
                embed_model_name=cfg.embed_model,
            )
            dev_ex, cal_ex, test_ex = split_grouped_dev_cal_test(corpus, dev_frac=0.30, cal_frac=0.20, test_frac=0.50, seed=seed)

        audit_rows = validate_dataset_integrity(corpus)
        audit_df = pd.DataFrame(audit_rows)
        audit_path = os.path.join(analysis_dir, "dataset_audit.csv")
        audit_df.to_csv(audit_path, index=False)
        print("\n=== DATASET INTEGRITY AUDIT ===")
        print(audit_df[["dataset", "n_examples", "n_groups", "n_answerable", "n_unanswerable", "mean_passage_words", "answer_in_supporting_rate", "license"]].to_string(index=False))

        # 2. Save exact frozen split assignments
        print(f"\n[Split] ({split_mode}) Zero-group-leakage split: dev={len(dev_ex)}, cal={len(cal_ex)}, test={len(test_ex)}")
        splits_payload = {
            "tag": tag,
            "split_mode": split_mode,
            "seed": seed,
            "n_per_dataset": n_per_dataset,
            "dev_ids": [e["id"] for e in dev_ex],
            "cal_ids": [e["id"] for e in cal_ex],
            "test_ids": [e["id"] for e in test_ex],
            "dev_groups": sorted({e["group_key"] for e in dev_ex}),
            "cal_groups": sorted({e["group_key"] for e in cal_ex}),
            "test_groups": sorted({e["group_key"] for e in test_ex}),
            "leakage_audit": leakage_audit,
        }
        with open(splits_path, "w", encoding="utf-8") as f:
            json.dump(splits_payload, f, indent=2)
        split_items = [("dev", e) for e in dev_ex] + [("cal", e) for e in cal_ex] + [("test", e) for e in test_ex]

        # 3. Single-pass full-passage retrieval + reranking shared across ALL policies
        pools = []
        for i, (sp, ex) in enumerate(tqdm(split_items, desc="[Retrieve Full Passages]")):
            pool = retriever.retrieve(
                query=ex["question"],
                contexts=ex["contexts"],
                seed=seed + i,
                deterministic=True,
                use_full_passages=True,
            )
            pools.append(pool)

        # 4. Build truly nested prompts across depths + TopK & UABA-Orig on exact same pool/budget
        nested_pending: List[Dict[str, Any]] = []
        topk_pending: List[Dict[str, Any]] = []
        uaba_pending: List[Dict[str, Any]] = []

        for (sp, ex), pool in zip(split_items, pools):
            for d_idx, dk in enumerate(sorted_depths):
                nc = build_nested_context(pool, depth_k=dk, max_context_tokens=max_context_tokens)
                nested_pending.append(
                    {
                        "split": sp,
                        "id": ex["id"],
                        "group_key": ex["group_key"],
                        "dataset": ex["dataset"],
                        "query_type": ex["query_type"],
                        "is_answerable": ex["is_answerable"],
                        "evidence_sufficient": ex.get("evidence_sufficient", ex["is_answerable"]),
                        "num_supporting_present": ex.get("num_supporting_present", 0),
                        "supporting_titles": ex.get("supporting_titles", []),
                        "depth_k": dk,
                        "depth_idx": d_idx,
                        "passages": nc.passages,
                        "is_supporting": nc.is_supporting,
                        "titles": nc.titles,
                        "context_tokens": nc.used_tokens,
                        "trimmed_last": nc.trimmed_last,
                        "question": ex["question"],
                        "answers": ex["answers"],
                        "retrieval_latency_ms": pool.retrieval_latency_ms,
                        "selection_latency_ms": 0.0,
                        "ret_features": pool.ret_features,
                    }
                )
            if sp == "test":
                for name, plist in (("TopK", topk_pending), ("UABA-Orig", uaba_pending)):
                    sel = run_selector(name, pool, base_budget=max_context_tokens, cfg=cfg)
                    plist.append(
                        {
                            "split": sp,
                            "id": ex["id"],
                            "group_key": ex["group_key"],
                            "dataset": ex["dataset"],
                            "query_type": ex["query_type"],
                            "is_answerable": ex["is_answerable"],
                            "evidence_sufficient": ex.get("evidence_sufficient", ex["is_answerable"]),
                            "num_supporting_present": ex.get("num_supporting_present", 0),
                            "supporting_titles": ex.get("supporting_titles", []),
                            "depth_k": len(sel.selected_docs),
                            "depth_idx": 0,
                            "passages": sel.selected_docs,
                            "is_supporting": sel.selected_is_gold,
                            "titles": sel.selected_titles,
                            "context_tokens": sel.used_tokens,
                            "trimmed_last": False,
                            "question": ex["question"],
                            "answers": ex["answers"],
                            "retrieval_latency_ms": pool.retrieval_latency_ms,
                            "selection_latency_ms": sel.selection_latency_ms,
                            "ret_features": pool.ret_features,
                        }
                    )

        # 5. Batched SLM generation (deduplicated & SQLite cached)
        all_pending = nested_pending + topk_pending + uaba_pending
        gen_inputs = [(p["question"], p["passages"], p["query_type"]) for p in all_pending]
        print(f"\n[Generate] Running {len(gen_inputs)} prompts on {model_name} (deduplicated & cached)...")
        gt0 = time.perf_counter()
        gen_outs = generator.generate_batch(gen_inputs)
        print(f"[Generate] Done in {time.perf_counter() - gt0:.1f}s")

        # 6. Batched DeBERTa NLI grounding (U_grd)
        grd_inputs = [(p["question"], g["prediction"], p["passages"]) for p, g in zip(all_pending, gen_outs)]
        print(f"[NLI] Grounding {len(grd_inputs)} outputs...")
        nt0 = time.perf_counter()
        grd_outs = grounder.score_batch(grd_inputs)
        print(f"[NLI] Done in {time.perf_counter() - nt0:.1f}s")

        # 7. Independent MiniCheck faithfulness evaluation (strictly on `test` split to save CPU)
        mc_scores: List[float] = [float("nan")] * len(all_pending)
        if minicheck is not None:
            test_idx = [i for i, p in enumerate(all_pending) if p["split"] == "test"]
            print(f"[MiniCheck] Evaluating {len(test_idx)} test outputs (non-truncating per-passage max)...")
            mt0 = time.perf_counter()
            sub_mc = minicheck.score_batch([grd_inputs[i] for i in test_idx])
            for i, s in zip(test_idx, sub_mc):
                mc_scores[i] = s
            print(f"[MiniCheck] Done in {time.perf_counter() - mt0:.1f}s")

        n_nest = len(nested_pending)
        n_tk = len(topk_pending)
        nested_recs = _build_records_from_outputs(nested_pending, gen_outs[:n_nest], grd_outs[:n_nest], mc_scores[:n_nest], cfg)
        topk_recs = _build_records_from_outputs(topk_pending, gen_outs[n_nest : n_nest + n_tk], grd_outs[n_nest : n_nest + n_tk], mc_scores[n_nest : n_nest + n_tk], cfg)
        uaba_recs = _build_records_from_outputs(uaba_pending, gen_outs[n_nest + n_tk :], grd_outs[n_nest + n_tk :], mc_scores[n_nest + n_tk :], cfg)

        nested_df = pd.DataFrame(nested_recs)
        topk_df = pd.DataFrame(topk_recs)
        uaba_df = pd.DataFrame(uaba_recs)

        # 8. Compute causal cross-depth stability features (using cached prediction embeddings!)
        unique_preds = list(dict.fromkeys(nested_df["prediction"].astype(str).tolist()))
        pred_embs = retriever.cached_embed(unique_preds)
        pred_emb_map = {p: e for p, e in zip(unique_preds, pred_embs)}

        stab_rows: List[Dict[str, float]] = [{} for _ in range(len(nested_df))]
        for qid, g in nested_df.groupby("id", sort=False):
            gs = g.sort_values("depth_idx")
            prev_rec = None
            prev_emb = None
            for idx, row in gs.iterrows():
                rd = row.to_dict()
                ce = pred_emb_map.get(str(rd["prediction"]))
                stab_rows[int(idx)] = compute_cross_depth_stability(prev_rec, rd, prev_emb, ce)
                prev_rec = rd
                prev_emb = ce
        stab_df = pd.DataFrame(stab_rows, index=nested_df.index)
        nested_df = pd.concat([nested_df, stab_df], axis=1)

        nested_df.to_csv(nested_csv, index=False)
        topk_df.to_csv(topk_csv, index=False)
        uaba_df.to_csv(uaba_csv, index=False)

    # 9. Run ALL policies (dev GroupKFold Brier C tuning -> cal CRC -> single test evaluation)
    policy_df, tuned_params = run_all_policies(
        nested_df,
        topk_df,
        uaba_df,
        depths=sorted_depths,
        cost_penalty=cost_penalty,
        crc_alphas=(0.10, 0.15, 0.20, 0.30),
        seed=seed,
    )
    policy_csv = os.path.join(output_dir, f"policies_test_{tag}.csv")
    policy_df.to_csv(policy_csv, index=False)

    # Save CRC marginal vs conditional audit table
    crc_rows = tuned_params.get("crc_audit_rows", [])
    if crc_rows:
        crc_df = pd.DataFrame(crc_rows)
        crc_df.to_csv(os.path.join(analysis_dir, f"crc_audit_{tag}.csv"), index=False)

    # Cost-penalty frontier sensitivity sweep (dev-tuned per penalty for iterative policies)
    frontier_rows: List[pd.DataFrame] = []
    for cp in (0.0, 0.01, 0.025, 0.05):
        pf_cp, _ = run_all_policies(
            nested_df,
            topk_df,
            uaba_df,
            depths=sorted_depths,
            cost_penalty=cp,
            crc_alphas=(),
            seed=seed,
        )
        keep_f = pf_cp[pf_cp["policy"].isin(["Confidence-Only Gate", "AB-RAG-TF", "AB-RAG (Learned)", "Sufficient-Context-Gate", "Axiomatic-UE Gate", "NCD-Gate", "NCD-Gate-3Action"])].copy()
        s_cp = _summarize_policies(keep_f)
        s_cp.insert(0, "cost_penalty", cp)
        frontier_rows.append(s_cp)
    if frontier_rows:
        pd.concat(frontier_rows, ignore_index=True).to_csv(
            os.path.join(analysis_dir, f"cost_frontier_{tag}.csv"), index=False
        )

    summary_df = _summarize_policies(policy_df)
    summary_df.to_csv(os.path.join(analysis_dir, f"policy_summary_{tag}.csv"), index=False)

    by_ds_df = (
        policy_df.groupby(["dataset", "policy"], as_index=False)[["f1", "em", "input_tokens_total", "generated_tokens_total", "slm_calls", "final_abstained", "hallucinated", "minicheck_support", "gold_recall"]]
        .mean()
    )
    by_ds_df.to_csv(os.path.join(analysis_dir, f"policy_by_dataset_{tag}.csv"), index=False)

    cal_df = _evaluate_depth_calibration(nested_df, seed=seed)
    cal_df.to_csv(os.path.join(analysis_dir, f"calibration_ablation_{tag}.csv"), index=False)

    stab_diag_df = _compute_stability_diagnostics(nested_df)
    if len(stab_diag_df):
        stab_diag_df.to_csv(os.path.join(analysis_dir, f"stability_diagnostics_{tag}.csv"), index=False)

    rq2_tests, rq2_examples = _compute_rq2_tests_and_examples(nested_df, seed=seed)
    if rq2_tests:
        with open(os.path.join(analysis_dir, f"rq2_tests_{tag}.json"), "w", encoding="utf-8") as f:
            json.dump(rq2_tests, f, indent=2)
    if len(rq2_examples):
        rq2_examples.to_csv(os.path.join(analysis_dir, f"rq2_lockin_audit_{tag}.csv"), index=False)

    paired_df = _compute_paired_tests(policy_df, ref="NCD-Gate")
    if len(paired_df):
        paired_df.to_csv(os.path.join(analysis_dir, f"paired_tests_{tag}.csv"), index=False)

    # Save full reproducible run metadata & dev-tuned thresholds
    meta = {
        "git_commit": _git_commit(),
        "tag": tag,
        "model": model_name,
        "split_mode": split_mode,
        "n_per_dataset": n_per_dataset,
        "depths": sorted_depths,
        "max_context_tokens": max_context_tokens,
        "cfg_max_budget": cfg.max_budget,
        "seed": seed,
        "n_dev": len(dev_ex),
        "n_cal": len(cal_ex),
        "n_test": len(test_ex),
        "max_input_tokens_nested": int(nested_df["input_tokens"].max()) if len(nested_df) else 0,
        "nested_gt_512_count": int((nested_df["input_tokens"] > 512).sum()) if len(nested_df) else 0,
        "mean_nli_latency_ms": float(nested_df["nli_latency_ms"].mean()) if len(nested_df) else 0.0,
        "mean_retrieval_latency_ms": float(nested_df["retrieval_latency_ms"].mean()) if len(nested_df) else 0.0,
        "tuned_params": tuned_params,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "cache_stats": cache.stats() if cache is not None else {},
        "leakage_audit": leakage_audit,
        "re_eval_only": bool(re_eval_only),
    }
    with open(os.path.join(output_dir, f"run_meta_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\n=== POLICY SUMMARY ({tag}, n_test={len(test_ex)}) ===")
    disp = [c for c in ["policy", "f1", "f1_context_faithful", "em", "gold_recall", "minicheck_accepted_only", "coverage", "hallucinated", "unsupported_answer", "slm_calls", "nli_calls", "input_tokens_total", "generated_tokens_total", "total_latency_ms"] if c in summary_df.columns]
    print(summary_df[disp].round(3).to_string(index=False))

    print("\n=== CALIBRATION / RISK-COVERAGE ABLATION (dev->test) ===")
    print(cal_df[cal_df["subset"] == "all_depths"][["model_name", "auroc", "auprc", "ece", "adaptive_ece", "brier", "aurc", "e_aurc", "selected_c"]].round(4).to_string(index=False))

    if crc_rows:
        print("\n=== CRC MARGINAL vs CONDITIONAL RISK AUDIT (cal->test) ===")
        print(pd.DataFrame(crc_rows)[["mode", "alpha", "cal_sufficient", "crc_accept_rate", "final_coverage", "empirical_marginal_risk", "cluster_marginal_risk", "conditional_selective_risk", "overall_f1"]].round(4).to_string(index=False))

    if len(stab_diag_df):
        print("\n=== CROSS-DEPTH STABILITY DIAGNOSTICS (test, all_transitions) ===")
        sd_all = stab_diag_df[stab_diag_df["transition_slice"] == "all_transitions"]
        print(sd_all[["stability_regime", "count", "mean_f1", "error_rate", "unanswerable_rate", "hallucination_rate", "mean_minicheck"]].round(3).to_string(index=False))

    print(f"\n[Done] Elapsed: {meta['elapsed_sec']:.1f}s | Saved under {output_dir}/ and {analysis_dir}/")
    if generator is not None:
        generator.unload()
    if cache is not None:
        cache.close()


def main() -> None:
    p = argparse.ArgumentParser(description="DC-UABA Truly Nested Full-Passage Benchmark")
    p.add_argument("--model", type=str, default="google/flan-t5-base")
    p.add_argument("--n-per-dataset", type=int, default=100)
    p.add_argument("--depths", type=int, nargs="+", default=[1, 2, 4, 6])
    p.add_argument("--max-context-tokens", type=int, default=512)
    p.add_argument("--output-dir", type=str, default="results")
    p.add_argument("--analysis-dir", type=str, default="legacy/pilot/analysis")
    p.add_argument("--tag", type=str, default="flan_t5_main")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cost-penalty", type=float, default=0.025)
    p.add_argument("--skip-minicheck", action="store_true")
    p.add_argument("--split-mode", type=str, choices=("isolated", "legacy"), default="isolated")
    p.add_argument("--re-eval-only", action="store_true")
    args = p.parse_args()
    run_nested_experiment(
        model_name=args.model,
        n_per_dataset=args.n_per_dataset,
        depths=args.depths,
        max_context_tokens=args.max_context_tokens,
        output_dir=args.output_dir,
        analysis_dir=args.analysis_dir,
        tag=args.tag,
        seed=args.seed,
        cost_penalty=args.cost_penalty,
        skip_minicheck=args.skip_minicheck,
        split_mode=args.split_mode,
        re_eval_only=args.re_eval_only,
    )


if __name__ == "__main__":
    main()
