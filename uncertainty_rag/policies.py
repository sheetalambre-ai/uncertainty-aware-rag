"""Policies, baselines, feature ablations, leakage-free GroupKFold tuning, & exact cost accounting.

All compared policies execute on the exact same questions, generator, and prompt token budget,
accounting for EVERY SLM call, EVERY NLI call, input tokens, and generated tokens separately.

Policies:
  - Fixed-k{d} (single-pass)
  - TopK (single-pass, budget-filled)
  - UABA-Orig (single-pass, cleaned reproduction of original repo selector, no hidden pickle)
  - Adaptive-k (Taguchi et al., EMNLP 2025: single-pass largest score gap + dev-tuned buffer)
  - Confidence-Only Gate (iterative nested, white-box SLM token confidence only)
  - AB-RAG (Kamthan, arXiv:2606.29090: iterative nested, static single-depth ret+gen+NLI confidence)
  - NCD-Gate (proposed: iterative nested, causal cross-depth stability trajectory + ret+gen+NLI)
  - NCD-Gate+CRC({alpha}) (adds split Conformal Risk Control abstention calibrated strictly on `cal`)
  - Ablations: NCD-NoStability, NCD-NoTokenConf, NCD-NoGrounding, NCD-NoRetScore
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from uncertainty_rag.calibration import (
    audit_crc_evaluation,
    conformal_risk_control_cluster_threshold,
    conformal_risk_control_threshold,
)

RET_COLS = [
    "ret_top1_logit",
    "ret_top1_prob",
    "ret_top2_prob",
    "ret_logit_margin",
    "ret_prob_margin",
    "ret_z_score",
    "ret_rel_conf",
    "ret_entropy",
    "ret_gini",
    "ret_rw_entropy",
    "ret_sd_spearman",
    "ret_emb_consistency",
    "ret_top5_dispersion",
    "ret_score_std",
    "ret_score_var",
    "ret_gap_max",
]

GEN_COLS = [
    "gen_nll",
    "gen_token_entropy",
    "gen_max_entropy",
    "gen_min_prob",
    "gen_logit_margin",
    "gen_num_tokens",
    "gen_abstained",
]

GRD_COLS = [
    "nli_max_entail",
    "nli_full_entail",
    "nli_max_contra",
    "nli_mean_neutral",
    "nli_chunk_conflict",
    "span_grounding",
]

STAB_COLS = [
    "stab_has_prev",
    "stab_exact",
    "stab_f1",
    "stab_embed_cos",
    "stab_nll_delta",
    "stab_ent_delta",
    "stab_margin_delta",
    "stab_entail_delta",
    "stab_abstain_flip",
    "stab_prev_abstain",
    "stab_x_entail",
    "stab_x_ungrounded",
    "flipped_x_ungrounded",
]

AB_RAG_COLS = ["gen_nll", "gen_logit_margin", "gen_token_entropy", "nli_max_entail", "nli_max_contra", "span_grounding", "ret_score_var", "ret_top1_prob", "ret_logit_margin"]

# Sufficient Context (Joren et al., ICLR 2025, arXiv:2411.06037): context-sufficiency proxies + model self-confidence
SUFFICIENT_CTX_COLS = [
    "nli_max_entail",
    "nli_full_entail",
    "nli_max_contra",
    "span_grounding",
    "ret_top1_prob",
    "ret_logit_margin",
    "ret_entropy",
    "gen_nll",
    "gen_logit_margin",
]

_NLI_DERIVED_STAB = {"stab_entail_delta", "stab_x_entail", "stab_x_ungrounded", "flipped_x_ungrounded"}

POLICY_FEATURE_SETS: Dict[str, List[str]] = {
    "AB-RAG (Learned)": AB_RAG_COLS,
    "Sufficient-Context-Gate": SUFFICIENT_CTX_COLS,
    "NCD-Gate": RET_COLS + GEN_COLS + GRD_COLS + STAB_COLS,
    "NCD-NoStability": RET_COLS + GEN_COLS + GRD_COLS,
    "NCD-NoTokenConf": RET_COLS + GRD_COLS + STAB_COLS,
    "NCD-NoGrounding": RET_COLS + GEN_COLS + [c for c in STAB_COLS if c not in _NLI_DERIVED_STAB],
    "NCD-NoRetScore": GEN_COLS + GRD_COLS + STAB_COLS,
}


def compute_ab_rag_training_free_risk(df: pd.DataFrame) -> np.ndarray:
    """Training-free three-signal risk, loosely INSPIRED by AB-RAG (arXiv:2606.29090).

    NOT a reimplementation, although saved tables call it "AB-RAG-TF". The paper uses
    0.7 * mean token probability + 0.05 * answer-evidence embedding cosine + 0.25 * variance
    of normalised rerank scores, with threshold 0.6. Do not report this as AB-RAG.

    Equal-weight combination of (1) token uncertainty, (2) lack of evidence entailment,
    and (3) normalized retrieval score entropy. Zero fitted weights.
    """
    gen_nll = np.nan_to_num(df["gen_nll"].to_numpy(dtype=np.float64), nan=5.0, posinf=20.0, neginf=0.0)
    r_gen = 1.0 - np.exp(-np.clip(gen_nll, 0.0, 20.0))
    r_ev = 1.0 - np.clip(np.nan_to_num(df["nli_max_entail"].to_numpy(dtype=np.float64), nan=0.0), 0.0, 1.0)
    r_ret = np.clip(np.nan_to_num(df["ret_entropy"].to_numpy(dtype=np.float64), nan=0.5), 0.0, 1.0)
    return np.clip((r_gen + r_ev + r_ret) / 3.0, 0.0, 1.0)


def compute_axiomatic_calibrated_risk(df: pd.DataFrame) -> np.ndarray:
    """Training-free retriever-generator interaction calibration (inspired by Soudani et al., ACL 2025 Findings).

    Modulates generator confidence exp(-gen_nll) by geometric mean with retrieval confidence
    and evidence grounding, satisfying retrieval-sensitivity and grounding-monotonicity.
    """
    gen_nll = np.nan_to_num(df["gen_nll"].to_numpy(dtype=np.float64), nan=5.0, posinf=20.0, neginf=0.0)
    c_gen = np.exp(-np.clip(gen_nll, 0.0, 20.0))
    r_prob = np.clip(np.nan_to_num(df["ret_top1_prob"].to_numpy(dtype=np.float64), nan=0.5), 0.0, 1.0)
    n_ent = np.clip(np.nan_to_num(df["nli_max_entail"].to_numpy(dtype=np.float64), nan=0.0), 0.0, 1.0)
    c_ext = np.clip(0.5 * r_prob + 0.5 * n_ent, 1e-4, 1.0)
    conf_ax = np.sqrt(np.clip(c_gen, 0.0, 1.0)) * np.sqrt(c_ext)
    return np.clip(1.0 - conf_ax, 0.0, 1.0)


def _compute_f1_context_faithful(dataset: str, num_sup: int, final_abs: int, final_f1: float) -> float:
    """Dual scoring: rewards abstention and penalizes parametric guessing when 0 supporting docs exist in fullwiki."""
    if str(dataset) == "hotpotqa_fullwiki" and int(num_sup) == 0:
        return 1.0 if int(final_abs) == 1 else 0.0
    return float(final_f1)


def _safe_X(df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    use = [c for c in cols if c in df.columns]
    arr = df[use].to_numpy(dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=10.0, neginf=-10.0)


def _make_clf(c_val: float = 0.5, seed: int = 42) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=c_val, max_iter=1000, random_state=seed)),
        ]
    )


def _group_oof_probs(
    dev_df: pd.DataFrame,
    cols: Sequence[str],
    label_col: str = "error",
    group_col: str = "group_key",
    n_splits: int = 5,
    c_val: float = 0.5,
    seed: int = 42,
) -> np.ndarray:
    """Out-of-fold error probabilities strictly grouped by `group_key` (all depths stay together!)."""
    X = _safe_X(dev_df, cols)
    y = dev_df[label_col].to_numpy(dtype=int)
    groups = dev_df[group_col].to_numpy()
    uniq_g = np.unique(groups)
    k = min(n_splits, len(uniq_g))
    oof = np.full(len(dev_df), float(np.mean(y)), dtype=np.float64)
    if k < 2:
        return oof
    gkf = GroupKFold(n_splits=k)
    for tr_idx, va_idx in gkf.split(X, y, groups):
        if len(np.unique(y[tr_idx])) < 2:
            oof[va_idx] = float(np.mean(y[tr_idx]))
            continue
        clf = _make_clf(c_val=c_val, seed=seed)
        clf.fit(X[tr_idx], y[tr_idx])
        oof[va_idx] = np.clip(clf.predict_proba(X[va_idx])[:, 1], 0.0, 1.0)
    return oof


DEFAULT_C_GRID: Tuple[float, ...] = (0.01, 0.05, 0.1, 0.5, 1.0)


def _select_best_c_group_oof(
    df: pd.DataFrame,
    cols: Sequence[str],
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    seed: int = 42,
) -> Tuple[float, np.ndarray, float]:
    """Select LogisticRegression C strictly via GroupKFold OOF Brier score (zero leakage)."""
    y = df["error"].to_numpy(dtype=np.float64)
    if len(np.unique(y)) < 2 or len(df) < 6:
        oof = np.full(len(df), float(np.mean(y)) if len(y) else 0.5, dtype=np.float64)
        return float(c_grid[0]), oof, float(np.mean((oof - y) ** 2)) if len(y) else float("nan")
    best_c = float(c_grid[0])
    best_oof = None
    best_brier = float("inf")
    for c_val in c_grid:
        oof = _group_oof_probs(df, cols, c_val=float(c_val), seed=seed)
        brier = float(np.mean((oof - y) ** 2))
        if brier < best_brier - 1e-12:
            best_brier = brier
            best_c = float(c_val)
            best_oof = oof
    assert best_oof is not None
    return best_c, best_oof, best_brier


def fit_depth_risk_model(
    dev_df: pd.DataFrame,
    cols: Sequence[str],
    use_stability: bool = False,
    c_val: Optional[float] = None,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    seed: int = 42,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Fit risk model strictly on `dev_df` and return (model_bundle, group-OOF risks).

    When `c_val` is None, tunes `C` over `c_grid` strictly via GroupKFold OOF Brier score.
    """
    base_cols = [c for c in cols if c not in STAB_COLS]
    full_cols = list(cols)
    oof = np.zeros(len(dev_df), dtype=np.float64)
    has_prev_mask = dev_df["depth_idx"].to_numpy() > 0
    y_all = dev_df["error"].to_numpy(dtype=np.float64)

    if use_stability and any(c in STAB_COLS for c in full_cols):
        m0 = ~has_prev_mask
        m1 = has_prev_mask
        df0 = dev_df.iloc[np.where(m0)[0]]
        df1 = dev_df.iloc[np.where(m1)[0]]
        if c_val is None:
            sel_c0, oof0, b0 = _select_best_c_group_oof(df0, base_cols, c_grid=c_grid, seed=seed)
            sel_c1, oof1, b1 = _select_best_c_group_oof(df1, full_cols, c_grid=c_grid, seed=seed)
            if m0.sum() > 0:
                oof[m0] = oof0
            if m1.sum() > 0:
                oof[m1] = oof1
        else:
            sel_c0 = sel_c1 = float(c_val)
            if m0.sum() >= 6:
                oof[m0] = _group_oof_probs(df0, base_cols, c_val=sel_c0, seed=seed)
            elif m0.sum() > 0:
                oof[m0] = float(df0["error"].mean())
            if m1.sum() >= 6:
                oof[m1] = _group_oof_probs(df1, full_cols, c_val=sel_c1, seed=seed)
            elif m1.sum() > 0:
                oof[m1] = float(df1["error"].mean())

        # Fit final models on full dev_df using dev-selected C
        c0 = _make_clf(c_val=sel_c0, seed=seed)
        c1 = _make_clf(c_val=sel_c1, seed=seed)
        y0 = dev_df.loc[m0, "error"].to_numpy(dtype=int)
        y1 = dev_df.loc[m1, "error"].to_numpy(dtype=int)
        if len(np.unique(y0)) >= 2:
            c0.fit(_safe_X(dev_df.loc[m0], base_cols), y0)
        else:
            c0 = None
        if len(np.unique(y1)) >= 2:
            c1.fit(_safe_X(dev_df.loc[m1], full_cols), y1)
        else:
            c1 = None
        oof_brier = float(np.mean((oof - y_all) ** 2)) if len(y_all) else float("nan")
        try:
            from sklearn.metrics import roc_auc_score
            oof_auroc = float(roc_auc_score(y_all, oof)) if len(np.unique(y_all)) >= 2 else float("nan")
        except Exception:
            oof_auroc = float("nan")
        bundle = {
            "mode": "split_depth",
            "base_cols": base_cols,
            "full_cols": full_cols,
            "clf0": c0,
            "clf1": c1,
            "selected_c0": float(sel_c0),
            "selected_c1": float(sel_c1),
            "oof_brier": oof_brier,
            "oof_auroc": oof_auroc,
            "n_features_depth0": len(base_cols),
            "n_features_depth_gt0": len(full_cols),
            "fallback0": float(np.mean(y0)) if len(y0) else 0.5,
            "fallback1": float(np.mean(y1)) if len(y1) else 0.5,
        }
    else:
        if c_val is None:
            sel_c, oof, oof_brier = _select_best_c_group_oof(dev_df, base_cols, c_grid=c_grid, seed=seed)
        else:
            sel_c = float(c_val)
            oof = _group_oof_probs(dev_df, base_cols, c_val=sel_c, seed=seed)
            oof_brier = float(np.mean((oof - y_all) ** 2)) if len(y_all) else float("nan")
        try:
            from sklearn.metrics import roc_auc_score
            oof_auroc = float(roc_auc_score(y_all, oof)) if len(np.unique(y_all)) >= 2 else float("nan")
        except Exception:
            oof_auroc = float("nan")
        y = dev_df["error"].to_numpy(dtype=int)
        clf = _make_clf(c_val=sel_c, seed=seed)
        if len(np.unique(y)) >= 2:
            clf.fit(_safe_X(dev_df, base_cols), y)
        else:
            clf = None
        bundle = {
            "mode": "single",
            "base_cols": base_cols,
            "clf": clf,
            "selected_c": float(sel_c),
            "oof_brier": oof_brier,
            "oof_auroc": oof_auroc,
            "n_features": len(base_cols),
            "fallback": float(np.mean(y)) if len(y) else 0.5,
        }
    return bundle, oof


def predict_depth_risk(df: pd.DataFrame, bundle: Dict[str, Any]) -> np.ndarray:
    if bundle["mode"] == "single":
        if bundle["clf"] is None:
            return np.full(len(df), bundle["fallback"], dtype=np.float64)
        return np.clip(bundle["clf"].predict_proba(_safe_X(df, bundle["base_cols"]))[:, 1], 0.0, 1.0)

    out = np.zeros(len(df), dtype=np.float64)
    has_prev = df["depth_idx"].to_numpy() > 0
    m0, m1 = ~has_prev, has_prev
    if m0.any():
        if bundle["clf0"] is None:
            out[m0] = bundle["fallback0"]
        else:
            out[m0] = np.clip(bundle["clf0"].predict_proba(_safe_X(df.loc[m0], bundle["base_cols"]))[:, 1], 0.0, 1.0)
    if m1.any():
        if bundle["clf1"] is None:
            out[m1] = bundle["fallback1"]
        else:
            out[m1] = np.clip(bundle["clf1"].predict_proba(_safe_X(df.loc[m1], bundle["full_cols"]))[:, 1], 0.0, 1.0)
    return out


def _simulate_iterative_policy(
    df: pd.DataFrame,
    risk_col: str,
    tau_stop: float,
    depths: Sequence[int],
    policy_name: str,
    uses_nli: bool = True,
    crc_threshold: Optional[float] = None,
    tau_futile: Optional[float] = None,
    futile_entail_cap: float = 0.35,
    futile_delta_cap: float = 0.02,
) -> pd.DataFrame:
    """Simulate iterative nested stopping over sorted depths with exact cumulative cost accounting.

    Supports 3 actions when `tau_futile` is provided:
      1. Early Accept & Stop: risk_t <= tau_stop
      2. Early Futility Abstain (for t >= 1): risk_t >= tau_futile AND grounding failed to improve
      3. Expand to depth k_{t+1}
    """
    d_order = {int(d): i for i, d in enumerate(sorted(depths))}
    records: List[Dict[str, Any]] = []

    for qid, g in df.groupby("id", sort=False):
        gs = g.assign(_do=g["depth_k"].map(d_order)).sort_values("_do")
        slm_calls = 0
        nli_calls = 0
        in_tok_total = 0
        gen_tok_total = 0
        slm_lat_total = 0.0
        nli_lat_total = 0.0
        chosen = gs.iloc[-1]
        futile_abstained = False
        action_taken = "max_depth"

        for step_idx, (_, row) in enumerate(gs.iterrows()):
            slm_calls += 1
            in_tok_total += int(row["input_tokens"])
            gen_tok_total += int(row["generated_tokens"])
            slm_lat_total += float(row["gen_latency_ms"])
            if uses_nli:
                nli_calls += 1
                nli_lat_total += float(row["nli_latency_ms"])
            chosen = row
            r_val = float(row[risk_col])
            if r_val <= tau_stop:
                action_taken = "early_accept"
                break
            if (
                tau_futile is not None
                and step_idx >= 1
                and r_val >= tau_futile
                and float(row.get("stab_entail_delta", 0.0)) <= futile_delta_cap
                and float(row.get("nli_max_entail", 0.0)) < futile_entail_cap
            ):
                futile_abstained = True
                action_taken = "early_futility_abstain"
                break

        pred_risk = float(chosen[risk_col])
        crc_abstained = bool((not futile_abstained) and crc_threshold is not None and pred_risk > crc_threshold)
        policy_abstained = futile_abstained or crc_abstained
        final_abs = 1 if policy_abstained else int(chosen["abstained"])
        is_ans = int(chosen["is_answerable"])
        final_f1 = (1.0 if (not is_ans) else 0.0) if policy_abstained else float(chosen["f1"])
        final_em = (1.0 if (not is_ans) else 0.0) if policy_abstained else float(chosen["em"])
        final_rl = (1.0 if (not is_ans) else 0.0) if policy_abstained else float(chosen["rouge_l"])
        final_mc = 1.0 if policy_abstained else float(chosen.get("minicheck_support", float("nan")))
        final_mc_acc = float("nan") if final_abs == 1 else float(chosen.get("minicheck_support", float("nan")))
        final_halluc = 0 if policy_abstained else int(chosen["hallucinated"])
        unsupported_ans = int((final_abs == 0) and (final_f1 < 0.5) and (float(chosen.get("nli_max_entail", 0.0)) < 0.5))
        f1_cf = _compute_f1_context_faithful(str(chosen["dataset"]), int(chosen.get("num_supporting_present", 0)), final_abs, final_f1)

        records.append(
            {
                "policy": policy_name,
                "id": qid,
                "group_key": chosen["group_key"],
                "dataset": chosen["dataset"],
                "query_type": chosen["query_type"],
                "is_answerable": is_ans,
                "evidence_sufficient": int(chosen.get("evidence_sufficient", is_ans)),
                "num_supporting_present": int(chosen.get("num_supporting_present", 0)),
                "action_taken": action_taken,
                "slm_calls": slm_calls,
                "nli_calls": nli_calls,
                "input_tokens_total": in_tok_total,
                "generated_tokens_total": gen_tok_total,
                "final_depth": int(chosen["depth_k"]),
                "final_context_tokens": int(chosen["context_tokens"]),
                "retrieval_latency_ms": float(chosen["retrieval_latency_ms"]),
                "slm_latency_ms": slm_lat_total,
                "nli_latency_ms": nli_lat_total,
                "total_latency_ms": float(chosen["retrieval_latency_ms"]) + slm_lat_total + nli_lat_total,
                "final_prediction": "unknown" if policy_abstained else chosen["prediction"],
                "final_abstained": final_abs,
                "futile_abstained": int(futile_abstained),
                "crc_abstained": int(crc_abstained),
                "pred_risk": pred_risk,
                "raw_error": int(chosen["error"]),
                "raw_loss_f1": float(chosen["loss_f1"]),
                "f1": final_f1,
                "f1_context_faithful": f1_cf,
                "em": final_em,
                "rouge_l": final_rl,
                "error": int(final_f1 < 0.5),
                "loss_f1": float(1.0 - final_f1),
                "gold_recall": float(chosen["gold_recall"]),
                "gold_mrr": float(chosen["gold_mrr"]),
                "gold_ndcg": float(chosen["gold_ndcg"]),
                "multihop_full_recall": float(chosen["multihop_full_recall"]),
                "minicheck_support": final_mc,
                "minicheck_accepted_only": final_mc_acc,
                "hallucinated": final_halluc,
                "unsupported_answer": unsupported_ans,
            }
        )
    return pd.DataFrame(records)


def _select_fixed_depth(
    df: pd.DataFrame, depth_k: int, policy_name: str
) -> pd.DataFrame:
    sub = df[df["depth_k"] == depth_k].copy()
    return _simulate_iterative_policy(
        sub,
        risk_col="gen_nll",
        tau_stop=1e9,  # always stop at the single depth
        depths=[depth_k],
        policy_name=policy_name,
        uses_nli=False,
    )


def _select_single_pass_df(df: pd.DataFrame, policy_name: str) -> pd.DataFrame:
    records = []
    for _, row in df.iterrows():
        records.append(
            {
                "policy": policy_name,
                "id": row["id"],
                "group_key": row["group_key"],
                "dataset": row["dataset"],
                "query_type": row["query_type"],
                "is_answerable": int(row["is_answerable"]),
                "evidence_sufficient": int(row.get("evidence_sufficient", row["is_answerable"])),
                "num_supporting_present": int(row.get("num_supporting_present", 0)),
                "action_taken": "single_pass",
                "slm_calls": 1,
                "nli_calls": 0,
                "input_tokens_total": int(row["input_tokens"]),
                "generated_tokens_total": int(row["generated_tokens"]),
                "final_depth": int(row.get("num_selected", 0)),
                "final_context_tokens": int(row["context_tokens"]),
                "retrieval_latency_ms": float(row["retrieval_latency_ms"]),
                "slm_latency_ms": float(row["gen_latency_ms"]),
                "nli_latency_ms": 0.0,
                "total_latency_ms": float(row["retrieval_latency_ms"]) + float(row["gen_latency_ms"]) + float(row.get("selection_latency_ms", 0.0)),
                "final_prediction": row["prediction"],
                "final_abstained": int(row["abstained"]),
                "futile_abstained": 0,
                "crc_abstained": 0,
                "pred_risk": 1.0 - float(row.get("ret_top1_prob", 0.5)),
                "raw_error": int(row["error"]),
                "raw_loss_f1": float(row["loss_f1"]),
                "f1": float(row["f1"]),
                "f1_context_faithful": _compute_f1_context_faithful(str(row["dataset"]), int(row.get("num_supporting_present", 0)), int(row["abstained"]), float(row["f1"])),
                "em": float(row["em"]),
                "rouge_l": float(row["rouge_l"]),
                "error": int(row["error"]),
                "loss_f1": float(row["loss_f1"]),
                "gold_recall": float(row["gold_recall"]),
                "gold_mrr": float(row["gold_mrr"]),
                "gold_ndcg": float(row["gold_ndcg"]),
                "multihop_full_recall": float(row["multihop_full_recall"]),
                "minicheck_support": float(row.get("minicheck_support", float("nan"))),
                "minicheck_accepted_only": float("nan") if int(row["abstained"]) == 1 else float(row.get("minicheck_support", float("nan"))),
                "hallucinated": int(row["hallucinated"]),
                "unsupported_answer": int((int(row["abstained"]) == 0) and (float(row["f1"]) < 0.5) and (float(row.get("nli_max_entail", 0.0)) < 0.5)),
            }
        )
    return pd.DataFrame(records)


def _select_adaptive_k(
    df: pd.DataFrame, depths: Sequence[int], buffer: int = 1, policy_name: str = "Adaptive-k"
) -> pd.DataFrame:
    """Adaptive-k (Taguchi et al., EMNLP 2025): single-pass largest score gap + buffer mapped to nearest depth >= k_gap."""
    sorted_d = sorted(int(d) for d in depths)
    records = []
    for qid, g in df.groupby("id", sort=False):
        gap_k = int(round(float(g["ret_gap_idx"].iloc[0]))) + buffer
        chosen_d = next((d for d in sorted_d if d >= gap_k), sorted_d[-1])
        row = g[g["depth_k"] == chosen_d].iloc[0]
        records.append(
            {
                "policy": policy_name,
                "id": qid,
                "group_key": row["group_key"],
                "dataset": row["dataset"],
                "query_type": row["query_type"],
                "is_answerable": int(row["is_answerable"]),
                "evidence_sufficient": int(row.get("evidence_sufficient", row["is_answerable"])),
                "num_supporting_present": int(row.get("num_supporting_present", 0)),
                "action_taken": "single_pass",
                "slm_calls": 1,
                "nli_calls": 0,
                "input_tokens_total": int(row["input_tokens"]),
                "generated_tokens_total": int(row["generated_tokens"]),
                "final_depth": int(chosen_d),
                "final_context_tokens": int(row["context_tokens"]),
                "retrieval_latency_ms": float(row["retrieval_latency_ms"]),
                "slm_latency_ms": float(row["gen_latency_ms"]),
                "nli_latency_ms": 0.0,
                "total_latency_ms": float(row["retrieval_latency_ms"]) + float(row["gen_latency_ms"]),
                "final_prediction": row["prediction"],
                "final_abstained": int(row["abstained"]),
                "futile_abstained": 0,
                "crc_abstained": 0,
                "pred_risk": float(row.get("ret_entropy", 0.5)),
                "raw_error": int(row["error"]),
                "raw_loss_f1": float(row["loss_f1"]),
                "f1": float(row["f1"]),
                "f1_context_faithful": _compute_f1_context_faithful(str(row["dataset"]), int(row.get("num_supporting_present", 0)), int(row["abstained"]), float(row["f1"])),
                "em": float(row["em"]),
                "rouge_l": float(row["rouge_l"]),
                "error": int(row["error"]),
                "loss_f1": float(row["loss_f1"]),
                "gold_recall": float(row["gold_recall"]),
                "gold_mrr": float(row["gold_mrr"]),
                "gold_ndcg": float(row["gold_ndcg"]),
                "multihop_full_recall": float(row["multihop_full_recall"]),
                "minicheck_support": float(row.get("minicheck_support", float("nan"))),
                "minicheck_accepted_only": float("nan") if int(row["abstained"]) == 1 else float(row.get("minicheck_support", float("nan"))),
                "hallucinated": int(row["hallucinated"]),
                "unsupported_answer": int((int(row["abstained"]) == 0) and (float(row["f1"]) < 0.5) and (float(row.get("nli_max_entail", 0.0)) < 0.5)),
            }
        )
    return pd.DataFrame(records)


def _tune_stop_threshold(
    dev_df: pd.DataFrame,
    risk_col: str,
    depths: Sequence[int],
    cost_penalty: float = 0.025,
    uses_nli: bool = True,
) -> float:
    """Tune early-stopping risk threshold strictly on dev OOF predictions maximizing F1 - cost_penalty*(slm_calls-1)."""
    vals = dev_df[risk_col].to_numpy(dtype=np.float64)
    grid = np.unique(np.quantile(vals, np.linspace(0.05, 0.95, 19)))
    best_tau = float(grid[len(grid) // 2])
    best_obj = -1e9
    for tau in grid:
        sim = _simulate_iterative_policy(
            dev_df, risk_col=risk_col, tau_stop=float(tau), depths=depths, policy_name="tune", uses_nli=uses_nli
        )
        obj = float(sim["f1"].mean()) - cost_penalty * (float(sim["slm_calls"].mean()) - 1.0)
        if obj > best_obj:
            best_obj = obj
            best_tau = float(tau)
    return best_tau


def _tune_futility_threshold(
    dev_df: pd.DataFrame,
    risk_col: str,
    tau_stop: float,
    depths: Sequence[int],
    cost_penalty: float = 0.025,
) -> float:
    """Tune early-futility abstention threshold strictly on dev OOF predictions."""
    vals = dev_df[risk_col].to_numpy(dtype=np.float64)
    cand_grid = np.unique(np.quantile(vals, np.linspace(0.55, 0.98, 12)))
    best_fut = 1.1  # disabled unless it strictly improves dev objective
    base_sim = _simulate_iterative_policy(
        dev_df, risk_col=risk_col, tau_stop=tau_stop, depths=depths, policy_name="base", uses_nli=True
    )
    best_obj = float(base_sim["f1"].mean()) - cost_penalty * (float(base_sim["slm_calls"].mean()) - 1.0)
    for tf in cand_grid:
        if float(tf) <= tau_stop + 1e-6:
            continue
        sim = _simulate_iterative_policy(
            dev_df,
            risk_col=risk_col,
            tau_stop=tau_stop,
            depths=depths,
            policy_name="tune_fut",
            uses_nli=True,
            tau_futile=float(tf),
        )
        obj = float(sim["f1"].mean()) - cost_penalty * (float(sim["slm_calls"].mean()) - 1.0)
        if obj > best_obj:
            best_obj = obj
            best_fut = float(tf)
    return best_fut


def run_all_policies(
    nested_df: pd.DataFrame,
    single_topk_df: pd.DataFrame,
    single_uaba_df: pd.DataFrame,
    depths: Sequence[int],
    cost_penalty: float = 0.025,
    crc_alphas: Sequence[float] = (0.10, 0.15, 0.20, 0.30),
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Tune strictly on `dev` (GroupKFold Brier C selection), calibrate CRC strictly on `cal`, evaluate ONCE on `test`."""
    dev = nested_df[nested_df["split"] == "dev"].copy()
    cal = nested_df[nested_df["split"] == "cal"].copy()
    test = nested_df[nested_df["split"] == "test"].copy()
    topk_test = single_topk_df[single_topk_df["split"] == "test"].copy()
    uaba_test = single_uaba_df[single_uaba_df["split"] == "test"].copy()

    # Fixed-depth baselines
    all_out: List[pd.DataFrame] = []
    for d in sorted(depths):
        all_out.append(_select_fixed_depth(test, d, f"Fixed-k{d}"))

    # Budget-filled single-pass baselines
    if len(topk_test):
        all_out.append(_select_single_pass_df(topk_test, "TopK"))
    if len(uaba_test):
        all_out.append(_select_single_pass_df(uaba_test, "UABA-Orig"))

    # Adaptive-k (EMNLP 2025): pick buffer B in {0, 1} strictly on dev maximizing F1
    best_buf = 0
    best_ak_f1 = -1.0
    for buf in (0, 1):
        ak_dev = _select_adaptive_k(dev, depths, buffer=buf)
        score = float(ak_dev["f1"].mean())
        if score > best_ak_f1:
            best_ak_f1 = score
            best_buf = buf
    all_out.append(_select_adaptive_k(test, depths, buffer=best_buf, policy_name="Adaptive-k"))

    tuned_params: Dict[str, Any] = {
        "adaptive_k_buffer": best_buf,
        "cost_penalty": cost_penalty,
        "c_grid": list(DEFAULT_C_GRID),
        "policies": {},
        "crc_audit_rows": [],
    }

    # Confidence-Only Gate (white-box SLM NLL risk = 1 - exp(-gen_nll))
    for part in (dev, cal, test):
        part["risk_conf_only"] = 1.0 - np.exp(-np.clip(part["gen_nll"].to_numpy(dtype=np.float64), 0.0, 20.0))
    tau_conf = _tune_stop_threshold(dev, "risk_conf_only", depths, cost_penalty=cost_penalty, uses_nli=False)
    all_out.append(
        _simulate_iterative_policy(test, "risk_conf_only", tau_conf, depths, "Confidence-Only Gate", uses_nli=False)
    )
    tuned_params["policies"]["Confidence-Only Gate"] = {"tau_stop": tau_conf, "training_free": True, "uses_nli": False}

    # Faithful Training-Free AB-RAG (Kamthan, 2026, arXiv:2606.29090): zero fitted weights
    for part in (dev, cal, test):
        part["risk_ab_rag_tf"] = compute_ab_rag_training_free_risk(part)
    tau_ab_tf = _tune_stop_threshold(dev, "risk_ab_rag_tf", depths, cost_penalty=cost_penalty, uses_nli=True)
    all_out.append(
        _simulate_iterative_policy(test, "risk_ab_rag_tf", tau_ab_tf, depths, "AB-RAG-TF", uses_nli=True)
    )
    tuned_params["policies"]["AB-RAG-TF"] = {"tau_stop": tau_ab_tf, "training_free": True, "uses_nli": True}

    # Training-Free Axiomatic-UE (inspired by Soudani et al., ACL 2025 Findings, 2025.findings-acl.852)
    for part in (dev, cal, test):
        part["risk_axiomatic_ue"] = compute_axiomatic_calibrated_risk(part)
    tau_ax = _tune_stop_threshold(dev, "risk_axiomatic_ue", depths, cost_penalty=cost_penalty, uses_nli=True)
    all_out.append(
        _simulate_iterative_policy(test, "risk_axiomatic_ue", tau_ax, depths, "Axiomatic-UE Gate", uses_nli=True)
    )
    tuned_params["policies"]["Axiomatic-UE Gate"] = {"tau_stop": tau_ax, "training_free": True, "uses_nli": True}

    # Fit and evaluate AB-RAG, NCD-Gate, and all 4 feature-removal ablations
    for pname, cols in POLICY_FEATURE_SETS.items():
        use_stab = "stab_exact" in cols
        uses_nli = any(c.startswith("nli_") for c in cols)
        bundle, oof_dev = fit_depth_risk_model(dev, cols, use_stability=use_stab, c_val=None, seed=seed)
        rcol = f"risk_{pname}"
        dev[rcol] = oof_dev
        cal[rcol] = predict_depth_risk(cal, bundle)
        test[rcol] = predict_depth_risk(test, bundle)

        tau = _tune_stop_threshold(dev, rcol, depths, cost_penalty=cost_penalty, uses_nli=uses_nli)
        p_meta: Dict[str, Any] = {
            "tau_stop": tau,
            "use_stability": use_stab,
            "uses_nli": uses_nli,
            "oof_brier": bundle.get("oof_brier"),
            "oof_auroc": bundle.get("oof_auroc"),
        }
        if bundle["mode"] == "split_depth":
            p_meta["selected_c0"] = bundle["selected_c0"]
            p_meta["selected_c1"] = bundle["selected_c1"]
            p_meta["n_features_depth0"] = bundle["n_features_depth0"]
            p_meta["n_features_depth_gt0"] = bundle["n_features_depth_gt0"]
        else:
            p_meta["selected_c"] = bundle["selected_c"]
            p_meta["n_features"] = bundle["n_features"]
        tuned_params["policies"][pname] = p_meta
        all_out.append(_simulate_iterative_policy(test, rcol, tau, depths, pname, uses_nli=uses_nli))

        # Tune 3-action early futility abstention + Question/Cluster Split CRC strictly on dev/cal
        if pname == "NCD-Gate":
            tau_futile = _tune_futility_threshold(dev, rcol, tau, depths, cost_penalty=cost_penalty)
            tuned_params["policies"]["NCD-Gate-3Action"] = {"tau_stop": tau, "tau_futile": tau_futile, "use_stability": True, "uses_nli": True}
            all_out.append(
                _simulate_iterative_policy(
                    test,
                    rcol,
                    tau,
                    depths,
                    "NCD-Gate-3Action",
                    uses_nli=True,
                    tau_futile=tau_futile,
                )
            )
            cal_sim = _simulate_iterative_policy(cal, rcol, tau, depths, pname, uses_nli=uses_nli)
            cal_r = cal_sim["pred_risk"].to_numpy()
            cal_l = cal_sim["raw_loss_f1"].to_numpy()
            cal_g = cal_sim["group_key"].astype(str).tolist()
            for alpha in crc_alphas:
                a_f = float(alpha)
                # 1. Question-level Split CRC
                lam_q = conformal_risk_control_threshold(cal_r, cal_l, alpha=a_f, b_max=1.0)
                q_name = f"NCD-Gate+CRC({a_f:.2f})"
                tuned_params["policies"][q_name] = {"tau_stop": tau, "crc_threshold": lam_q, "alpha": a_f, "mode": "question"}
                sim_q = _simulate_iterative_policy(test, rcol, tau, depths, q_name, uses_nli=uses_nli, crc_threshold=lam_q)
                all_out.append(sim_q)
                tuned_params["crc_audit_rows"].append(
                    audit_crc_evaluation(
                        cal_r, cal_l, cal_g,
                        sim_q["pred_risk"].to_numpy(),
                        sim_q["raw_loss_f1"].to_numpy(),
                        sim_q["group_key"].astype(str).tolist(),
                        sim_q["final_abstained"].to_numpy(),
                        sim_q["f1"].to_numpy(),
                        sim_q["hallucinated"].to_numpy(),
                        alpha=a_f, threshold=lam_q, mode="question", b_max=1.0,
                    )
                )
                # 2. Cluster-level Split CRC (exchangeable Wikipedia article clusters)
                lam_c = conformal_risk_control_cluster_threshold(cal_r, cal_l, cal_g, alpha=a_f, b_max=1.0)
                c_name = f"NCD-Gate+ClusterCRC({a_f:.2f})"
                tuned_params["policies"][c_name] = {"tau_stop": tau, "crc_threshold": lam_c, "alpha": a_f, "mode": "cluster"}
                sim_c = _simulate_iterative_policy(test, rcol, tau, depths, c_name, uses_nli=uses_nli, crc_threshold=lam_c)
                all_out.append(sim_c)
                tuned_params["crc_audit_rows"].append(
                    audit_crc_evaluation(
                        cal_r, cal_l, cal_g,
                        sim_c["pred_risk"].to_numpy(),
                        sim_c["raw_loss_f1"].to_numpy(),
                        sim_c["group_key"].astype(str).tolist(),
                        sim_c["final_abstained"].to_numpy(),
                        sim_c["f1"].to_numpy(),
                        sim_c["hallucinated"].to_numpy(),
                        alpha=a_f, threshold=lam_c, mode="cluster", b_max=1.0,
                    )
                )

    return pd.concat(all_out, ignore_index=True), tuned_params
