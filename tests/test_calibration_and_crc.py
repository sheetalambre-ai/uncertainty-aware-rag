import numpy as np
import pandas as pd

from uncertainty_rag.pilot.calibration import (
    FEATURE_GROUPS,
    conformal_risk_control_cluster_threshold,
    evaluate_crc_single,
    fit_and_predict_risk,
    selective_risk_control_threshold,
)


def test_split_crc_finite_sample_guarantee():
    rng = np.random.default_rng(123)
    for alpha in (0.05, 0.10, 0.20):
        marginal_risks = []
        for _ in range(200):
            n = 300
            scores = rng.uniform(0.0, 1.0, size=n)
            losses = (rng.uniform(0.0, 1.0, size=n) < scores).astype(float)
            res = evaluate_crc_single(scores[:150], losses[:150], scores[150:], losses[150:], alpha=alpha)
            marginal_risks.append(res["marginal_risk"])
        # Expected marginal risk over exchangeable draws must be <= alpha (with tiny MC tol)
        assert float(np.mean(marginal_risks)) <= alpha + 0.015


def test_sgr_selective_risk_control():
    rng = np.random.default_rng(7)
    n_cal, n_test = 400, 400
    r_cal = rng.uniform(0.0, 1.0, size=n_cal)
    e_cal = (rng.uniform(0.0, 1.0, size=n_cal) < r_cal ** 1.5).astype(int)
    r_test = rng.uniform(0.0, 1.0, size=n_test)
    e_test = (rng.uniform(0.0, 1.0, size=n_test) < r_test ** 1.5).astype(int)

    lam = selective_risk_control_threshold(r_cal, e_cal, alpha_sel=0.15, delta=0.05)
    acc = r_test <= lam
    assert np.any(acc)
    assert float(np.mean(e_test[acc])) <= 0.18


def test_trifactor_uq_pipeline_no_leakage():
    rng = np.random.default_rng(99)
    n = 120
    cols = FEATURE_GROUPS["TriFactor"]
    data = {c: rng.normal(size=n) for c in cols}
    signal = data["ret_top1_logit"] - data["gen_nll"] + data["nli_max_entail"]
    data["error"] = (signal < 0.0).astype(int)
    df = pd.DataFrame(data)
    tr, ev = df.iloc[:70], df.iloc[70:]
    probs = fit_and_predict_risk(tr, ev, cols, model_type="logreg", seed=42)
    assert probs.shape == (50,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(ev["error"], probs) > 0.85


def test_cluster_crc_finite_sample_guarantee():
    rng = np.random.default_rng(2026)
    alpha = 0.20
    cluster_risks_all = []
    for _ in range(200):
        # 120 variable-sized clusters (size 1 to 4): 60 cal, 60 test
        r_list, l_list, c_list = [], [], []
        for ci in range(120):
            sz = int(rng.integers(1, 5))
            base = float(rng.uniform(0.0, 1.0))
            for _j in range(sz):
                sc = float(np.clip(base + rng.normal(0.0, 0.1), 0.0, 1.0))
                loss = float(rng.uniform(0.0, 1.0) < sc)
                r_list.append(sc)
                l_list.append(loss)
                c_list.append(f"c_{ci}")
        r_arr = np.asarray(r_list)
        l_arr = np.asarray(l_list)
        c_arr = np.asarray(c_list)
        cal_set = {f"c_{i}" for i in range(60)}
        cm = np.array([c in cal_set for c in c_arr])
        lam = conformal_risk_control_cluster_threshold(r_arr[cm], l_arr[cm], c_arr[cm], alpha=alpha, b_max=1.0)
        tm = ~cm
        test_cl_risks = []
        for cid in sorted(set(c_arr[tm].tolist())):
            idx = np.where(tm & (c_arr == cid))[0]
            test_cl_risks.append(float(np.mean(l_arr[idx] * (r_arr[idx] <= lam))))
        cluster_risks_all.append(float(np.mean(test_cl_risks)))
    assert float(np.mean(cluster_risks_all)) <= alpha + 0.015
