"""The raw question file contains dataset text and is not published. Without it, tests use a stand-in with the same structure:
real identifiers, datasets and clusters from data/v4_scores.csv, invented questions and passages, fresh random subsets and orders.

Set STAND_IN_QUESTIONS=1 to use the stand-in even where the real file exists.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]


PILOT_DATASETS = ("squad_v2", "hotpot_qa", "google___boolq")


def pytest_collection_modifyitems(items):
    """The pilot's loader tests read the real datasets, offline. They are skipped where those are not downloaded."""
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    cache = Path(os.environ.get("HF_DATASETS_CACHE", home / "datasets"))
    if all((cache / n).is_dir() for n in PILOT_DATASETS):
        return
    for item in items:
        if item.get_closest_marker("needs_datasets"):
            item.add_marker(pytest.mark.skip(reason="SQuAD v2, HotpotQA and BoolQ are not downloaded (python experiments/v4_setup.py)"))


def stand_in_questions():
    from uncertainty_rag.controls import control_orders

    d = pd.read_csv(ROOT / "data" / "v4_scores.csv")
    d = d[d.model == "flan"][["id", "dataset", "cluster", "answerable"]].assign(split="main")
    pilot = [dict(id=f"pilot-{n}-{i}", dataset=n, cluster=f"pilot-{n}-{i}", answerable=True, split="pilot") for i in range(30) for n in d.dataset.unique()]
    rng, rows = np.random.default_rng(0), []
    for i, q in enumerate(pilot + d.to_dict("records")):
        subsets, perms = control_orders(6, [1, 2, 4], 3, rng)
        yes_no = q["dataset"] == "boolq"
        rows.append(q | dict(q=f"Question {i}?", cluster=str(q["cluster"]), qtype="boolean" if yes_no else "factoid",
                             golds=(["yes"] if yes_no else [f"answer {i}"]) if q["answerable"] else [],
                             passages=[f"Passage {j} for question {i}." for j in range(6)], is_gold=[True] + [False] * 5,
                             rerank=[5.0 - j for j in range(6)], subsets=subsets, perms=perms, n_gold_in_corpus=1))
    return rows


@pytest.fixture(scope="session", autouse=True)
def question_file(tmp_path_factory):
    import v4d_run as D
    import v4d_sim as V

    real = (D.STRONG / "questions.jsonl").exists() and (D.OUT / "questions.jsonl").exists()
    if real and not os.environ.get("STAND_IN_QUESTIONS"):
        yield
        return
    base, text = tmp_path_factory.mktemp("questions"), "".join(json.dumps(q) + "\n" for q in stand_in_questions())
    for name in ("v4", "v4d"):
        (base / name).mkdir()
        (base / name / "questions.jsonl").write_text(text, encoding="utf-8")
    with pytest.MonkeyPatch.context() as m:
        m.setattr(D, "STRONG", base / "v4")
        m.setattr(D, "OUT", base / "v4d")
        m.setattr(V, "STRONG", base / "v4")
        yield
