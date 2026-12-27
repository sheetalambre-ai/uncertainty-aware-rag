"""Regression tests for the 2026-12-26 corrections: refitted intervals, near-zero rule, cut-off answers. See STATS_VALIDATION_REPORT.md."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import v4_analyze as A  # noqa: E402
import v4c_analyze as Z  # noqa: E402
import v4d_analyze as An  # noqa: E402
import v4d_models as M  # noqa: E402
import v4d_run as D  # noqa: E402
import v4d_sim as V  # noqa: E402
import v4d_stats as T  # noqa: E402
import v4d_truncation as K  # noqa: E402
from uncertainty_rag.controls import cluster_bootstrap, stratified_auroc  # noqa: E402


@pytest.fixture(scope="module")
def study():
    return V.simulate(V.study_design(), np.random.default_rng(3), **V.SCENARIOS["small_mixed"][1])


def test_many_weighted_fits_equal_scikit_learn(study):
    y, X = study.error.to_numpy(), T.design(study, V.FEATURES + ["dis_nested"])
    W = np.random.default_rng(1).poisson(1, (3, len(y))).astype(float)
    for w, b in zip(W, T.fit_logistic(X, y.astype(float), W)):
        i = np.repeat(np.arange(len(y)), w.astype(int))
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, tol=1e-10)).fit(X[i, :-1], y[i])
        assert np.abs(m.decision_function(X[:, :-1]) - X @ b).max() < 1e-4


def test_scores_without_fitting_keep_v4s_exact_draws(study):
    y, raw = study.error.to_numpy(), {s: study[f"dis_{s}"].to_numpy() for s in ("nested", "subset")}
    old = cluster_bootstrap(raw, y, study.dataset.to_numpy(), study.cluster.to_numpy(), 30)
    new = T.refit_bootstrap(study, raw, {"LR": V.FEATURES}, y, 30)
    assert all((old[k] == new[k]).all() for k in raw)


def test_folds_keep_clusters_whole_and_balanced():
    sizes = np.array([25] * 8 + [2] * 40 + [1] * 700 + [0] * 50)
    a, b = (T.assign_folds(sizes, np.random.default_rng(i)) for i in (0, 1))
    assert np.ptp(np.bincount(a, sizes, minlength=5)) <= 1 and (a != b).any()  # one fold per cluster; the split varies


def test_a_question_never_predicts_its_own_copy():
    """Pure noise: leaking copies across folds would push the refitted AUROC well above one half."""
    S = V.simulate(V.study_design(100), np.random.default_rng(0), base=0.0, cluster_sd=0.0)
    d = T.refit_bootstrap(S, {}, {"LR": V.FEATURES}, S.error.to_numpy(), 40)["LR"]
    assert abs(d.mean() - 0.5) < 0.05


def test_regression_intervals_are_refitted_and_centred_but_signal_intervals_are_v4s(study):
    y, st = study.error.to_numpy(), study.dataset.to_numpy()
    sc = {s: study[f"dis_{s}"].to_numpy() for s in ("nested", "subset")} | {m: A.crossfit(study, An.FITTED[m], y) for m in ("LR", "LR+nested")}
    old = cluster_bootstrap(sc, y, st, study.cluster.to_numpy(), 200)
    new = An.bootstrap(study, sc, 200)
    h1 = [f("x", "H1", "nested", "subset", sc, b, y, st) for f, b in ((Z.contrast, old), (An.contrast, new))]
    assert all(h1[0][k] == h1[1][k] for k in h1[0]) and h1[1]["interval"] == "percentile"
    o, n = (f("x", "H4", "LR+nested", "LR", sc, b, y, st) for f, b in ((Z.contrast, old), (An.contrast, new)))
    assert o["diff"] == n["diff"] and n["interval"] == "refit"
    assert n["hi"] - n["lo"] > 1.1 * (o["hi"] - o["lo"])
    assert (n["lo"] + n["hi"]) / 2 == pytest.approx(n["diff"])
    assert n["lo90"] > n["lo"] and (n["p"] < 0.05) == (n["lo"] > 0 or n["hi"] < 0)


@pytest.mark.parametrize("centre,sd,want", [(0.0, 0.01, "near zero"), (0.0, 0.05, "unresolved"), (0.035, 0.02, "unresolved"), (0.12, 0.03, "beyond the margin"),
                                            (-0.12, 0.03, "beyond the margin"), (0.025, 0.01, "unresolved")])
def test_a_wide_interval_is_never_near_zero(centre, sd, want):
    assert An.near_zero(centre + sd * np.random.default_rng(0).normal(size=20000)) == want


def test_the_near_zero_margin_is_v4s_and_is_in_the_protocol():
    text = (ROOT / "experiments" / "V4D_PROTOCOL.md").read_text(encoding="utf-8")
    assert A.MARGIN == 0.03 and "90% interval of the gap lies inside ±.03" in text and "+/-0.03" in (ROOT / "experiments" / "V4_PROTOCOL.md").read_text(encoding="utf-8")


def test_cut_off_answers_get_their_own_outcome():
    df = pd.DataFrame(dict(dataset="d", abstain=[0, 0, 0, 0, 1, 1], error=[0, 0, 1, 1, 1, 0], cut=[0, 1, 0, 1, 0, 1], cut_others=0, cut_samples=np.nan, has_gold=[1, 1, 0, 1, 0, 0]))
    df[["abstain", "error", "cut", "has_gold"]] = df[["abstain", "error", "cut", "has_gold"]].astype(bool)
    assert list(K.outcome(df)) == ["right, complete", "right, cut off", "wrong, complete", "wrong, cut off", "refused, complete", "refused, cut off"]
    r = K.table("m", df)[0]
    assert (r["cut_off"], r["wrong, cut off"], r["pct_of_wrong_cut_off"], r["wrong_cut_off_with_gold"]) == (3, 1, 50.0, 1)
    assert np.isnan(r["samples_cut_off_pct"])  # not stored is not zero


def test_the_token_limit_depends_on_the_question_type():
    assert (K.cap("boolean"), K.cap("factoid"), K.cap("bridge")) == (8, 24, 24)


def test_samples_that_never_end_their_turn_are_flagged():
    class Ids(list):
        tolist = lambda self: list(self)

    class Tok:
        batch_decode = lambda self, ids, **kw: ["text"] * len(ids)

    w = M._EndWatch(Tok(), 9)
    assert w.batch_decode(Ids([[1, 2, 9, 9], [1, 2, 3, 4]]), skip_special_tokens=True) == ["text"] * 2
    assert w.cut == [False, True]


def test_main_rows_must_say_which_samples_were_cut_off():
    s, q = M.MODELS["qwen3"], D.questions("main")[0]
    made = dict(tag="qwen3", repo=s.repo, revision=s.revision, precision="bf16", gpu="g", torch="1", transformers="1")
    row = dict(id=q["id"], made_by=made, out={c: {} for c in D.R.prompts_for(q)}, samples_raw=["a"] * 10)
    with pytest.raises(ValueError):
        D.check_rows([row], "qwen3", "main")
    D.check_rows([row | {"samples_cut": [False] * 10}], "qwen3", "main")


def test_planted_answers_are_recovered_from_raw_text(tmp_path, monkeypatch):
    """Raw rows -> parsing -> scoring files -> analysis table gives back every planted signal, error, refusal and cut-off answer."""
    import v4d_sim_e2e as E

    monkeypatch.setattr(E, "ROOT", tmp_path)
    monkeypatch.setattr(E, "TABLES", tmp_path / "tables")
    monkeypatch.setattr(E, "PLANTED", {"gemma3": (1.3, 0.4)})
    for obj, name in ((D, "OUT"), (An, "AN"), (D.R, "OUT"), (D.C, "OUT"), (D.R, "nli"), (D.C, "semantic"), (A, "OUT")):
        monkeypatch.setattr(obj, name, getattr(obj, name))  # restored afterwards
    E.write()
    got, want = An.load("gemma3").set_index("id"), pd.read_csv(tmp_path / "truth_gemma3.csv").set_index("id")
    want = want.loc[got.index]
    for c in [f"dis_{s}" for s in A.SIGNALS] + ["sample10"]:
        assert np.allclose(got[c], want[c])
    assert (got.error == want.error).all() and (got.abstain == want.abstain).all() and (got.cut == want.cut).all() and want.cut.sum() > 10


def test_simulation_shortcut_equals_the_study_bootstrap():
    import v4d_sim as V
    from uncertainty_rag.controls import cluster_bootstrap

    S = V.simulate(V.study_design(60), np.random.default_rng(3), nested=0.5, other=0.2)
    y, st, cl = S.error.to_numpy(), np.unique(S.dataset, return_inverse=True)[1], S.cluster.to_numpy()
    raw = {s: S[f"dis_{s}"].to_numpy() for s in V.SIG}
    slow, fast = cluster_bootstrap(raw, y, st, cl, 40), V.fast_draws(raw, y, st, cl, 40)
    for k in raw:
        np.testing.assert_allclose(fast[k], slow[k], atol=1e-12, rtol=0)
