"""Aggregate 3-model × 3-seed results, run pooled cluster-paired tests, and generate plots."""

from __future__ import annotations

import glob
import json
import os
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import fisher_exact
from sklearn.metrics import roc_auc_score

from uncertainty_rag.metrics import cluster_paired_comparison, holm_bonferroni_adjust

MODEL_FAMILIES: Dict[str, List[str]] = {
    "flan-t5-base": ["flan_t5_s42", "flan_t5_s123", "flan_t5_s2026"],
    "SmolLM2-360M-Instruct": ["smollm2_360m_s42", "smollm2_360m_s123", "smollm2_360m_s2026"],
    "Qwen2.5-1.5B-Instruct": ["qwen15b_s42", "qwen15b_s123", "qwen15b_s2026"],
}


def main() -> None:
    res_dir = "results/multiseed"
    ana_dir = "legacy/pilot/analysis/multiseed"
    plot_dir = "legacy/pilot/plots/multiseed"
    os.makedirs(plot_dir, exist_ok=True)

    pol_agg_rows = []
    cal_agg_rows = []
    paired_rows = []
    rq2_rows = []
    integrity_audit: Dict[str, object] = {}

    for mlabel, tags in MODEL_FAMILIES.items():
        avail = [t for t in tags if os.path.exists(os.path.join(res_dir, f"policies_test_{t}.csv"))]
        if not avail:
            continue

        # 0. Cross-seed overlap & budget-fairness integrity audit
        split_maps = {t: json.load(open(os.path.join(res_dir, f"splits_{t}.json"))) for t in avail}
        pw_ov = {}
        for i in range(len(avail)):
            for j in range(i + 1, len(avail)):
                a, b = avail[i], avail[j]
                sa, sb = split_maps[a], split_maps[b]
                pw_ov[f"{a}_vs_{b}"] = {
                    "test_id_overlap": len(set(sa["test_ids"]) & set(sb["test_ids"])),
                    "test_group_overlap": len(set(sa["test_groups"]) & set(sb["test_groups"])),
                    "a_test_in_b_dev": len(set(sa["test_ids"]) & set(sb["dev_ids"])),
                    "a_test_in_b_cal": len(set(sa["test_ids"]) & set(sb["cal_ids"])),
                    "b_test_in_a_dev": len(set(sb["test_ids"]) & set(sa["dev_ids"])),
                    "b_test_in_a_cal": len(set(sb["test_ids"]) & set(sa["cal_ids"])),
                }
        budget_audit = {}
        feat_auroc_audit = {}
        for t in avail:
            nr = pd.read_csv(os.path.join(res_dir, f"nested_raw_{t}.csv"))
            te = nr[nr["split"] == "test"]
            max_k = int(te["depth_k"].max())
            u_p = os.path.join(res_dir, f"single_uaba_{t}.csv")
            tk_p = os.path.join(res_dir, f"single_topk_{t}.csv")
            b_rec = {
                "nested_max_ctx_tok": int(te["context_tokens"].max()),
                "nested_max_in_tok": int(te["input_tokens"].max()),
                "nested_gt_512_in": int((te["input_tokens"] > 512).sum()),
                "fixed_kmax_trimmed_last": int(te[te["depth_k"] == max_k]["trimmed_last"].sum()) if "trimmed_last" in te.columns else None,
                "n_test_q": int(te["id"].nunique()),
            }
            if os.path.exists(u_p):
                udf = pd.read_csv(u_p)
                b_rec["uaba_max_ctx_tok"] = int(udf["context_tokens"].max())
                b_rec["uaba_gt_384_ctx"] = int((udf["context_tokens"] > 384).sum())
                b_rec["uaba_max_in_tok"] = int(udf["input_tokens"].max())
                b_rec["uaba_gt_512_in"] = int((udf["input_tokens"] > 512).sum())
            if os.path.exists(tk_p):
                tkdf = pd.read_csv(tk_p)
                b_rec["topk_max_ctx_tok"] = int(tkdf["context_tokens"].max())
                b_rec["topk_gt_384_ctx"] = int((tkdf["context_tokens"] > 384).sum())
                b_rec["topk_gt_512_in"] = int((tkdf["input_tokens"] > 512).sum())
            budget_audit[t] = b_rec

            y_te = te["error"].to_numpy()
            f_aucs = {}
            for fn in ("gen_nll", "gen_token_entropy", "nli_max_entail", "span_grounding", "ret_top1_prob", "ret_entropy", "stab_exact"):
                if fn in te.columns:
                    v = np.nan_to_num(te[fn].to_numpy(dtype=np.float64), nan=0.0)
                    if len(np.unique(y_te)) >= 2 and np.std(v) > 1e-12:
                        f_aucs[fn] = round(float(roc_auc_score(y_te, v)), 4)
            feat_auroc_audit[t] = f_aucs

        uniq_ids = set().union(*(set(split_maps[t]["test_ids"]) for t in avail))
        uniq_grps = set().union(*(set(split_maps[t]["test_groups"]) for t in avail))
        integrity_audit[mlabel] = {
            "tags": avail,
            "pooled_test_rows": sum(len(split_maps[t]["test_ids"]) for t in avail),
            "unique_test_ids": len(uniq_ids),
            "unique_test_groups": len(uniq_grps),
            "pairwise_cross_seed_overlap": pw_ov,
            "budget_audit": budget_audit,
            "single_feature_auroc_test": feat_auroc_audit,
        }

        # 1. Per-seed policy summaries -> mean ± std
        seed_sums = []
        pooled_pol = []
        seed_cals = []
        pooled_nested = []
        for t in avail:
            sdf = pd.read_csv(os.path.join(ana_dir, f"policy_summary_{t}.csv"))
            sdf["seed_tag"] = t
            seed_sums.append(sdf)

            pdf = pd.read_csv(os.path.join(res_dir, f"policies_test_{t}.csv"))
            pdf["seed_tag"] = t
            pdf["uid"] = t + "::" + pdf["id"].astype(str)
            # Use true shared group_key (do NOT prefix seed_tag) to avoid cross-seed pseudo-replication!
            pdf["ucluster"] = pdf["group_key"].astype(str)
            pooled_pol.append(pdf)

            cdf = pd.read_csv(os.path.join(ana_dir, f"calibration_ablation_{t}.csv"))
            cdf["seed_tag"] = t
            seed_cals.append(cdf)

            ndf = pd.read_csv(os.path.join(res_dir, f"nested_raw_{t}.csv"))
            ndf["seed_tag"] = t
            ndf["ucluster"] = ndf["group_key"].astype(str)
            pooled_nested.append(ndf)

        all_s = pd.concat(seed_sums, ignore_index=True)
        metrics_p = ["f1", "f1_context_faithful", "em", "gold_recall", "coverage", "hallucinated", "unsupported_answer", "slm_calls", "nli_calls", "input_tokens_total", "generated_tokens_total", "total_latency_ms"]
        present_p = [m for m in metrics_p if m in all_s.columns]
        grp = all_s.groupby("policy")[present_p].agg(["mean", "std"]).reset_index()
        grp.columns = ["policy"] + [f"{c}_{st}" for c, st in grp.columns[1:]]
        grp.insert(0, "n_seeds", len(avail))
        grp.insert(0, "model", mlabel)
        pol_agg_rows.append(grp)

        # 2. Pooled cluster-paired tests across 3 seeds vs NCD-Gate
        pp_df = pd.concat(pooled_pol, ignore_index=True)
        ref_df = pp_df[pp_df["policy"] == "NCD-Gate"].set_index("uid")
        others = sorted(p for p in pp_df["policy"].unique() if p != "NCD-Gate" and "CRC" not in p)
        for metric in ("f1", "f1_context_faithful", "input_tokens_total", "total_latency_ms"):
            if metric not in pp_df.columns:
                continue
            temp_g, pws, pps = [], [], []
            for oth in others:
                odf = pp_df[pp_df["policy"] == oth].set_index("uid")
                common = ref_df.index.intersection(odf.index)
                res = cluster_paired_comparison(
                    ref_df.loc[common, metric],
                    odf.loc[common, metric],
                    ref_df.loc[common, "ucluster"],
                    n_boot=1000,
                    n_perm=2000,
                )
                res.update({"model": mlabel, "metric": metric, "policy": "NCD-Gate", "baseline": oth})
                temp_g.append(res)
                pws.append(res["p_wilcoxon"])
                pps.append(res["p_permutation"])
            adj_w = holm_bonferroni_adjust(pws)
            adj_p = holm_bonferroni_adjust(pps)
            for r, aw, ap in zip(temp_g, adj_w, adj_p):
                r["p_wilcoxon_holm"] = aw
                r["p_perm_holm"] = ap
                paired_rows.append(r)

        # 3. Calibration & clean ablation mean ± std across seeds
        all_c = pd.concat(seed_cals, ignore_index=True)
        cm = ["auroc", "auprc", "ece", "adaptive_ece", "brier", "aurc", "e_aurc"]
        cgrp = all_c.groupby(["subset", "model_name"])[cm].agg(["mean", "std"]).reset_index()
        cgrp.columns = ["subset", "model_name"] + [f"{c}_{st}" for c, st in cgrp.columns[2:]]
        cgrp.insert(0, "n_seeds", len(avail))
        cgrp.insert(0, "model", mlabel)
        cal_agg_rows.append(cgrp)

        # 4. Pooled 5-state RQ2 diagnostics across 3 seeds
        pn = pd.concat(pooled_nested, ignore_index=True)
        sub = pn[(pn["split"] == "test") & (pn["depth_idx"] >= 1)].copy()
        ab_m = sub["abstained"].round().astype(int) == 1
        st_m = sub["stab_exact"].round().astype(int) == 1
        gr_m = sub["nli_max_entail"].astype(float) >= 0.5
        sub["regime"] = np.where(
            ab_m,
            "Abstained",
            np.where(st_m & gr_m, "Stable + Grounded", np.where(st_m & ~gr_m, "Stable + Ungrounded", np.where(~st_m & gr_m, "Flipped + Grounded", "Flipped + Ungrounded"))),
        )
        sub["unanswerable"] = 1 - sub["is_answerable"]
        rsum = sub.groupby("regime", as_index=False).agg(
            count=("id", "count"),
            mean_f1=("f1", "mean"),
            error_rate=("error", "mean"),
            unanswerable_rate=("unanswerable", "mean"),
            halluc_rate=("hallucinated", "mean"),
            mean_nli=("nli_max_entail", "mean"),
        )
        # Non-abstaining Fisher exact on error (depth_idx==1)
        f1_sub = sub[sub["depth_idx"] == 1]
        su = f1_sub[f1_sub["regime"] == "Stable + Ungrounded"]["error"]
        sg = f1_sub[f1_sub["regime"] == "Stable + Grounded"]["error"]
        if len(su) and len(sg):
            _, p_f = fisher_exact([[int(su.sum()), int(len(su) - su.sum())], [int(sg.sum()), int(len(sg) - sg.sum())]])
        else:
            p_f = float("nan")
        rsum.insert(0, "model", mlabel)
        rsum["fisher_p_su_vs_sg_d1"] = float(p_f)
        rq2_rows.append(rsum)

    pol_all = pd.concat(pol_agg_rows, ignore_index=True)
    pol_all.to_csv(os.path.join(ana_dir, "multiseed_policy_summary.csv"), index=False)
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(os.path.join(ana_dir, "multiseed_paired_tests.csv"), index=False)
    cal_all = pd.concat(cal_agg_rows, ignore_index=True)
    cal_all.to_csv(os.path.join(ana_dir, "multiseed_calibration_ablation.csv"), index=False)
    rq2_all = pd.concat(rq2_rows, ignore_index=True)
    rq2_all.to_csv(os.path.join(ana_dir, "multiseed_rq2_summary.csv"), index=False)
    with open(os.path.join(ana_dir, "multiseed_integrity_audit.json"), "w", encoding="utf-8") as af:
        json.dump(integrity_audit, af, indent=2)

    # 5. Aggregate corruption robustness tables if present
    c_files = sorted(glob.glob(os.path.join(ana_dir, "corruption_pilot_*.csv")))
    cp_files = sorted(glob.glob(os.path.join(ana_dir, "corruption_policies_*.csv")))
    corr_all = pd.concat([pd.read_csv(f) for f in c_files], ignore_index=True) if c_files else pd.DataFrame()
    corr_pol = pd.concat([pd.read_csv(f) for f in cp_files], ignore_index=True) if cp_files else pd.DataFrame()
    if len(corr_all):
        corr_all.to_csv(os.path.join(ana_dir, "multiseed_corruption_summary.csv"), index=False)
    if len(corr_pol):
        corr_pol.to_csv(os.path.join(ana_dir, "multiseed_corruption_policies.csv"), index=False)

    # 6. Generate 3 multi-model publication plots
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    plt.rcParams.update({"figure.dpi": 200, "savefig.dpi": 300, "savefig.bbox": "tight"})

    models_present = list(pol_all["model"].unique())
    key_pols = ["Fixed-k1", "TopK", "UABA-Orig", "Adaptive-k", "Confidence-Only Gate", "AB-RAG-TF", "AB-RAG (Learned)", "Sufficient-Context-Gate", "Axiomatic-UE Gate", "NCD-Gate", "NCD-Gate-3Action"]
    fig, axes = plt.subplots(1, len(models_present), figsize=(5.2 * len(models_present), 4.6), sharey=False)
    if len(models_present) == 1:
        axes = [axes]
    for ax, ml in zip(axes, models_present):
        sub = pol_all[(pol_all["model"] == ml) & (pol_all["policy"].isin(key_pols))].sort_values(["f1_mean", "input_tokens_total_mean"])
        for _, r in sub.iterrows():
            col = "#d62728" if r["policy"].startswith("NCD-Gate") else ("#ff7f0e" if "AB-RAG" in r["policy"] else "#1f77b4")
            sz = 120 if r["policy"].startswith("NCD-Gate") else 70
            ax.scatter(r["input_tokens_total_mean"], r["f1_mean"], color=col, s=sz, alpha=0.9)
        # Place labels with greedy vertical stagger to avoid overlap on tied F1 rows.
        xr = max(sub["input_tokens_total_mean"].max() - sub["input_tokens_total_mean"].min(), 1.0)
        yr = max(sub["f1_mean"].max() - sub["f1_mean"].min(), 0.01)
        placed = []
        for _, r in sub.iterrows():
            x, y = float(r["input_tokens_total_mean"]), float(r["f1_mean"])
            lbl = r["policy"].replace(" Gate", "")
            dy_pts = 4
            for px, py, pdy in placed:
                if abs(x - px) / xr < 0.30 and abs(y - py) / yr < 0.08:
                    if abs(dy_pts - pdy) < 10:
                        dy_pts = pdy + (10 if dy_pts >= 0 else -10)
            placed.append((x, y, dy_pts))
            ha = "right" if x > sub["input_tokens_total_mean"].min() + 0.78 * xr else "left"
            dx_pts = -5 if ha == "right" else 5
            ax.annotate(lbl, (x, y), xytext=(dx_pts, dy_pts), textcoords="offset points", fontsize=6.0, ha=ha, alpha=0.92)
        ax.margins(x=0.14, y=0.18)
        n_s = int(sub["n_seeds"].iloc[0]) if len(sub) else 0
        s_lbl = "seed" if n_s == 1 else "seeds"
        ax.set_title(f"{ml}\n({n_s} {s_lbl})")
        ax.set_xlabel("Mean Cumulative Input Tokens")
        ax.set_ylabel("Mean QA F1")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "ms_01_model_comparison_frontier.png"))
    fig.savefig(os.path.join(plot_dir, "ms_01_model_comparison_frontier.pdf"))
    plt.close(fig)

    # IMPORTANT: sharey=False because each subplot sorts estimators by its own AUROC;
    # sharey=True previously caused the rightmost subplot to overwrite the left y-labels.
    fig, axes = plt.subplots(1, len(models_present), figsize=(6.6 * len(models_present), 4.8), sharey=False)
    if len(models_present) == 1:
        axes = [axes]
    for ax, ml in zip(axes, models_present):
        sub = cal_all[(cal_all["model"] == ml) & (cal_all["subset"] == "all_depths")].sort_values("auroc_mean", ascending=True)
        y_pos = np.arange(len(sub))
        ax.barh(y_pos, sub["auroc_mean"], xerr=sub["auroc_std"].fillna(0.0), color=["#d62728" if m == "NCD-Gate" else "#1f77b4" for m in sub["model_name"]], alpha=0.88, capsize=2)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["model_name"], fontsize=7.5)
        ax.axvline(0.5, color="k", linestyle=":", linewidth=0.9)
        ax.set_xlim(0.3, 1.0)
        n_s = int(sub["n_seeds"].iloc[0]) if len(sub) else 0
        s_lbl = "seed" if n_s == 1 else "seeds"
        ax.set_title(f"{ml}\nAUROC ({'mean ± std, ' if n_s > 1 else ''}{n_s} {s_lbl})")
        ax.set_xlabel("Error Detection AUROC")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "ms_02_calibration_ablations_3models.png"))
    fig.savefig(os.path.join(plot_dir, "ms_02_calibration_ablations_3models.pdf"))
    plt.close(fig)

    if len(corr_all):
        fig, ax = plt.subplots(figsize=(9.0, 4.5))
        sns.barplot(data=corr_all, x="risk_model", y="corruption_detect_auroc", hue="tag", ax=ax)
        ax.axhline(0.5, color="k", linestyle=":")
        ax.set_ylim(0.0, 1.05)
        ax.set_title("Controlled Retrieval Corruption Detection AUROC (0% vs 100% drop)")
        ax.set_ylabel("AUROC (detecting dropped context)")
        ax.set_xlabel("")
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, "ms_03_corruption_robustness.png"))
        fig.savefig(os.path.join(plot_dir, "ms_03_corruption_robustness.pdf"))
        plt.close(fig)

    print("[Aggregate] Saved multiseed tables & plots under analysis/multiseed/ and plots/multiseed/")


if __name__ == "__main__":
    main()
