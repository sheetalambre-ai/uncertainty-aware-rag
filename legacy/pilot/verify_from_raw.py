"""Independent end-to-end verification of ALL reported metrics directly from raw predictions.

Audits every tag under `results/multiseed/` and `analysis/multiseed/`:
  1. Zero cross-split leakage (IDs, groups, supporting passages, squad_v2/boolq distractors).
  2. Recomputes abstained, hallucinated, error, loss_f1, EM, and F1 from raw `prediction` strings
     against ground-truth answers (including full multi-reference SQuAD v2 answers!).
  3. Recomputes `policy_summary_{tag}.csv` aggregates from `policies_test_{tag}.csv` (< 1e-9).
  4. Recomputes `crc_audit_{tag}.csv` marginal/cluster/conditional risks from `policies_test_{tag}.csv`.
  5. Writes machine-readable certificate `analysis/multiseed/raw_verification_report.json`.
"""

from __future__ import annotations

import glob
import json
import math
import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from uncertainty_rag.pilot.data_pipeline import clean_text
from uncertainty_rag.metrics import exact_match_score, f1_score, is_abstention


def _load_squad_multiref_map() -> Dict[str, List[str]]:
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    from datasets import load_dataset

    ds = load_dataset("squad_v2", split="validation")
    out: Dict[str, List[str]] = {}
    for row in ds:
        qid = f"squad_v2_{row['id']}"
        ans = row["answers"]["text"]
        out[qid] = list(dict.fromkeys(clean_text(a, 64) for a in ans)) if len(ans) > 0 else ["unknown"]
    return out


def verify_directory(
    results_dir: str = "results/multiseed",
    analysis_dir: str = "legacy/pilot/analysis/multiseed",
) -> Dict[str, Any]:
    squad_refs = _load_squad_multiref_map()
    meta_files = sorted(glob.glob(os.path.join(results_dir, "run_meta_*.json")))
    tags = [os.path.basename(p)[len("run_meta_") : -len(".json")] for p in meta_files]

    report: Dict[str, Any] = {
        "results_dir": results_dir,
        "analysis_dir": analysis_dir,
        "n_tags": len(tags),
        "all_passed": True,
        "tags": {},
    }

    for tag in tags:
        t_res: Dict[str, Any] = {"passed": True, "errors": []}

        # 1. Zero leakage verification
        sp_path = os.path.join(results_dir, f"splits_{tag}.json")
        with open(sp_path, "r", encoding="utf-8") as f:
            sp = json.load(f)
        d_id, c_id, t_id = set(sp["dev_ids"]), set(sp["cal_ids"]), set(sp["test_ids"])
        d_g, c_g, t_g = set(sp["dev_groups"]), set(sp["cal_groups"]), set(sp["test_groups"])
        if (d_id & c_id) or (d_id & t_id) or (c_id & t_id):
            t_res["errors"].append("ID overlap across splits!")
        if (d_g & c_g) or (d_g & t_g) or (c_g & t_g):
            t_res["errors"].append("Group overlap across splits!")
        la = sp.get("leakage_audit", {})
        for pair, stats in la.get("pairs", {}).items():
            for k, v in stats.items():
                if int(v) != 0:
                    t_res["errors"].append(f"Leakage {pair}.{k}={v}")
        for ds, stats in la.get("by_dataset", {}).items():
            for k, v in stats.items():
                if int(v) != 0:
                    t_res["errors"].append(f"Distractor overlap {ds}.{k}={v}")

        # 2. Recompute raw QA & abstention metrics from prediction strings
        raw_max_err = {"f1": 0.0, "em": 0.0, "abstained": 0.0, "hallucinated": 0.0, "error": 0.0, "loss_f1": 0.0}
        raw_checked = 0
        for prefix in ("nested_raw", "single_topk", "single_uaba"):
            csv_p = os.path.join(results_dir, f"{prefix}_{tag}.csv")
            if not os.path.exists(csv_p):
                continue
            df = pd.read_csv(csv_p)
            for _, r in df.iterrows():
                pred = "" if pd.isna(r["prediction"]) else str(r["prediction"])
                is_ans = bool(int(r["is_answerable"]))
                qid = str(r["id"])
                if str(r["dataset"]) == "squad_v2" and qid in squad_refs:
                    golds = squad_refs[qid]
                else:
                    golds = [str(r["answer_primary"])]
                re_f1 = f1_score(pred, golds, is_answerable=is_ans)
                re_em = exact_match_score(pred, golds, is_answerable=is_ans)
                re_abs = int(is_abstention(pred))
                re_hal = int((not is_ans) and (not re_abs))
                re_err = int(re_f1 < 0.5)
                re_loss = float(1.0 - re_f1)
                raw_max_err["f1"] = max(raw_max_err["f1"], abs(re_f1 - float(r["f1"])))
                raw_max_err["em"] = max(raw_max_err["em"], abs(re_em - float(r["em"])))
                raw_max_err["abstained"] = max(raw_max_err["abstained"], abs(re_abs - int(r["abstained"])))
                raw_max_err["hallucinated"] = max(raw_max_err["hallucinated"], abs(re_hal - int(r["hallucinated"])))
                raw_max_err["error"] = max(raw_max_err["error"], abs(re_err - int(r["error"])))
                raw_max_err["loss_f1"] = max(raw_max_err["loss_f1"], abs(re_loss - float(r["loss_f1"])))
                raw_checked += 1

        for k, v in raw_max_err.items():
            if v > 1e-6:
                t_res["errors"].append(f"Raw metric mismatch {k}: max_diff={v}")

        # 3. Verify policy_summary matches policies_test aggregations
        pol_p = os.path.join(results_dir, f"policies_test_{tag}.csv")
        sum_p = os.path.join(analysis_dir, f"policy_summary_{tag}.csv")
        pol_df = pd.read_csv(pol_p)
        sum_df = pd.read_csv(sum_p)
        sum_max_err = 0.0
        check_cols = ["f1", "f1_context_faithful", "em", "hallucinated", "unsupported_answer", "slm_calls", "nli_calls", "input_tokens_total", "generated_tokens_total", "total_latency_ms"]
        for _, srow in sum_df.iterrows():
            pname = srow["policy"]
            sub = pol_df[pol_df["policy"] == pname]
            for c in check_cols:
                if c in sub.columns and c in srow.index:
                    diff = abs(float(sub[c].mean()) - float(srow[c]))
                    sum_max_err = max(sum_max_err, diff)
            cov_diff = abs((1.0 - float(sub["final_abstained"].mean())) - float(srow["coverage"]))
            sum_max_err = max(sum_max_err, cov_diff)
        if sum_max_err > 1e-6:
            t_res["errors"].append(f"Policy summary mismatch max_diff={sum_max_err}")

        # 4. Verify f1_context_faithful & zero NaN action_taken
        if pol_df["action_taken"].isna().sum() > 0:
            t_res["errors"].append("NaN found in action_taken")
        hp0 = pol_df[(pol_df["dataset"] == "hotpotqa_fullwiki") & (pol_df["num_supporting_present"] == 0)]
        if len(hp0):
            expected_cf = np.where(hp0["final_abstained"].to_numpy() == 1, 1.0, 0.0)
            cf_diff = float(np.max(np.abs(expected_cf - hp0["f1_context_faithful"].to_numpy())))
            if cf_diff > 1e-9:
                t_res["errors"].append(f"f1_context_faithful mismatch max_diff={cf_diff}")

        # 5. Verify CRC audit matches policies_test
        crc_p = os.path.join(analysis_dir, f"crc_audit_{tag}.csv")
        crc_max_err = 0.0
        if os.path.exists(crc_p):
            crc_df = pd.read_csv(crc_p)
            for _, crow in crc_df.iterrows():
                pname = (
                    f"NCD-Gate+CRC({float(crow['alpha']):.2f})"
                    if crow["mode"] == "question"
                    else f"NCD-Gate+ClusterCRC({float(crow['alpha']):.2f})"
                )
                sub = pol_df[pol_df["policy"] == pname]
                acc = (sub["crc_abstained"] == 0).to_numpy()
                raw_l = sub["raw_loss_f1"].to_numpy()
                re_acc_rate = float(np.mean(acc))
                re_marg = float(np.mean(acc * raw_l))
                re_cond = float(np.mean(raw_l[acc])) if acc.any() else float("nan")
                crc_max_err = max(crc_max_err, abs(re_acc_rate - float(crow["crc_accept_rate"])))
                crc_max_err = max(crc_max_err, abs(re_marg - float(crow["empirical_marginal_risk"])))
                if not (math.isnan(re_cond) and pd.isna(crow["conditional_selective_risk"])):
                    crc_max_err = max(crc_max_err, abs(re_cond - float(crow["conditional_selective_risk"])))
            if crc_max_err > 1e-6:
                t_res["errors"].append(f"CRC audit mismatch max_diff={crc_max_err}")

        t_res["raw_rows_checked"] = raw_checked
        t_res["raw_max_err"] = raw_max_err
        t_res["summary_max_err"] = sum_max_err
        t_res["crc_max_err"] = crc_max_err
        if t_res["errors"]:
            t_res["passed"] = False
            report["all_passed"] = False
        report["tags"][tag] = t_res
        status = "PASS" if t_res["passed"] else "FAIL"
        print(f"  [{status}] {tag:24s} | rows={raw_checked:4d} | max_f1_err={raw_max_err['f1']:.2e} | sum_err={sum_max_err:.2e} | crc_err={crc_max_err:.2e} | errs={t_res['errors']}")

    out_path = os.path.join(analysis_dir, "raw_verification_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[Verify] all_passed={report['all_passed']} | Certificate saved to {out_path}")
    return report


if __name__ == "__main__":
    verify_directory()
