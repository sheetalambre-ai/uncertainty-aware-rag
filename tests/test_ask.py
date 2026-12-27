"""The question-answering command: file reading, the agreement check, and the quoted error rates."""
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from uncertainty_rag import ask as M

ROOT = Path(__file__).resolve().parents[1]


class FakeGenerator:
    """Returns set answers and records the prompts it was given."""

    def __init__(self, full, top):
        self.answers, self.items = (full, top), None

    def generate_batch(self, items):
        self.items = items
        return [{"prediction": a, "input_truncated": 0.0} for a in self.answers]


class FakeRetriever:
    def retrieve(self, question, passages, use_full_passages):
        assert use_full_passages
        return SimpleNamespace(chunks=[p["text"] for p in passages], chunk_titles=[p["title"] for p in passages])


@pytest.mark.parametrize("full, top, status, score", [
    ("1974", "1974", "agrees", 1.0),
    ("The Main Dome", "main dome.", "agrees", 1.0),
    ("1981", "unknown", "differs", 0.0),
    ("south side", "south gate", "differs", 0.5),
    ("unknown", "1974", "no answer", 0.0),
    ("unknown", "unknown", "no answer", 1.0),
])
def test_status(full, top, status, score):
    _, _, got, label = M.check_answer("q", ["a", "b"], FakeGenerator(full, top))
    assert (label, got) == (status, score)


def test_second_prompt_holds_only_the_top_passage():
    g = FakeGenerator("x", "x")
    r = M.ask("q", [{"title": str(i), "text": f"p{i}"} for i in range(9)], FakeRetriever(), g, yes_no=True)
    assert g.items == [("q", [f"p{i}" for i in range(6)], "boolean"), ("q", ["p0"], "boolean")]
    assert r.sources == [str(i) for i in range(6)]


def test_reading_keeps_every_word_and_skips_headings(tmp_path):
    words = [f"w{i}" for i in range(500)]
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.md").write_text("# Title\r\n\r\n" + " ".join(words) + "\n\nshort one\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("\ufeffcafé\n\n\n", encoding="utf-8")
    (tmp_path / "c.pdf").write_bytes(b"%PDF")
    got = M.read_passages(tmp_path)
    assert [p["title"] for p in got] == ["b.txt", "sub/a.md", "sub/a.md", "sub/a.md", "sub/a.md"]
    assert got[0]["text"] == "café"
    assert " ".join(p["text"] for p in got[1:4]).split() == words
    assert max(len(p["text"].split()) for p in got) == M.MAX_WORDS


@pytest.mark.parametrize("question, passages, message", [("  ", [{"title": "a", "text": "b"}], "empty"), ("q", [], "no text")])
def test_bad_input_is_refused(question, passages, message):
    with pytest.raises(ValueError, match=message):
        M.ask(question, passages, FakeRetriever(), FakeGenerator("x", "x"))


def test_empty_folder_exits_with_a_message(tmp_path, capsys):
    assert M.main(["--docs", str(tmp_path), "q"]) == 2
    assert "no text found" in capsys.readouterr().err


def test_report_quotes_a_rate_only_for_studied_models():
    r = M.Checked("q", "x", "y", 0.0, "differs", ["a"], False)
    assert "of answers in this group were wrong" in M.render(r, "Qwen/Qwen2.5-1.5B-Instruct")
    assert "In the study" not in M.render(r, "some/other-model")
    json.dumps(r.__dict__)


def test_quoted_error_rates_match_the_released_scores():
    d = pd.read_csv(ROOT / "data" / "v4_scores.csv")
    d = d[(d.split == "confirm") & ~d.abstain]
    for tag, name in (("flan", "google/flan-t5-base"), ("qwen", "Qwen/Qwen2.5-1.5B-Instruct")):
        m = d[d.model == tag]
        same = m.dis_top1 == 0
        assert M.STUDY_ERROR[name] == pytest.approx((m.error[same].mean(), m.error[~same].mean()), abs=0.0006)


def test_released_scores_hold_no_text():
    d = pd.read_csv(ROOT / "data" / "v4_scores.csv")
    assert len(d) == 3600 and not d.duplicated(["model", "id"]).any()
    assert set(d.select_dtypes("object")) == {"model", "split", "dataset", "id"}
