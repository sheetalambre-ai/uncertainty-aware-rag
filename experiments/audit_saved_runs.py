"""Third-pass audit: test suspected v0.3.1 confounds against SAVED raw outputs (read-only).

Writes analysis/v4/audit_saved_runs.csv. No model is loaded and no original file is modified.
"""
from __future__ import annotations
import glob, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

def auc(y, s):
    y = np.asarray(y); s = np.asarray(s, float)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")

rows = []
for p in sorted(glob.glob("results/multiseed/nested_raw_*.csv") + glob.glob("results/pilot_v2/nested_raw_*.csv")):
    tag = os.path.basename(p)[11:-4]
    d = pd.read_csv(p).sort_values(["id", "depth_idx"])
    g = d.groupby("id")
    for c in ("context_tokens", "num_selected", "input_tokens", "prediction", "gen_nll", "nli_max_entail", "depth_k"):
        d["prev_" + c] = g[c].shift(1)
    t = d[d.depth_idx > 0].copy()
    # A. Same prompt at consecutive depths (budget already exhausted): "stability" is a tautology.
    t["dup"] = (t.context_tokens == t.prev_context_tokens) & (t.num_selected == t.prev_num_selected) & (t.input_tokens == t.prev_input_tokens)
    te = t[t.split == "test"]
    same = te[(te.stab_exact == 1) & (te.abstained == 0)]
    deep_same = same[same.prev_depth_k >= 2]
    # C. Headroom: oracle depth choice against the best fixed depth
    test = d[d.split == "test"]
    piv = test.pivot(index="id", columns="depth_k", values="f1")
    rec = test.pivot(index="id", columns="depth_k", values="gold_recall")
    rows.append(dict(
        tag=tag, n_test=test.id.nunique(),
        dup_prompt_rate=te.dup.mean(),
        dup_rate_last=te[te.depth_idx == te.depth_idx.max()].dup.mean(),
        stab_given_dup=te[te.dup].stab_exact.mean(), stab_given_new=te[~te.dup].stab_exact.mean(),
        # B. max-entailment only reads passages 1-2, so its delta is dead beyond k=2 for a repeated answer
        entail_delta_zero_deep=float((deep_same.stab_entail_delta.abs() < 1e-9).mean()), n_deep_same=len(deep_same),
        recall_k1=rec.iloc[:, 0].mean(), recall_kmax=rec.iloc[:, -1].mean(),
        f1_by_depth=" ".join(f"{k}:{v:.3f}" for k, v in piv.mean().items()),
        best_fixed_f1=piv.mean().max(), oracle_f1=piv.max(axis=1).mean(),
        frac_q_f1_varies=float((piv.max(axis=1) - piv.min(axis=1) > 1e-9).mean()),
        auc_unstable_all=auc(te.error, 1 - te.stab_exact),
        auc_unstable_nodup=auc(te[~te.dup].error, 1 - te[~te.dup].stab_exact),
        n_nodup=int((~te.dup).sum()),
        trunc_nli_full=float((test.context_tokens > 340).mean()),
    ))
out = pd.DataFrame(rows)
os.makedirs("analysis/v4", exist_ok=True)
out.to_csv("analysis/v4/audit_saved_runs.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 50)
print(out.round(3).T.to_string())
