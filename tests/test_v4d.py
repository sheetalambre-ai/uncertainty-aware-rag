import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import v4_analyze as A  # noqa: E402
import v4d_lock as K  # noqa: E402
import v4d_models as M  # noqa: E402
import v4d_run as D  # noqa: E402


class Tok:
    """Minimal tokenizer: optionally prepends BOS both in the template and when encoding, as Llama and Gemma do."""

    chat_template, bos_token, bos_token_id = "x", "<s>", 1

    def __init__(self, adds_bos):
        self.adds_bos, self.kw = adds_bos, None

    def apply_chat_template(self, msgs, tokenize, add_generation_prompt, **kw):
        self.kw = kw
        assert [m["role"] for m in msgs] == ["system", "user"] and add_generation_prompt and not tokenize
        return "<s>" + "|".join(m["content"] for m in msgs)

    def __call__(self, text):
        return SimpleNamespace(input_ids=([1] if self.adds_bos else []) + [5])


@pytest.mark.parametrize("adds_bos", [True, False])
def test_exactly_one_bos_and_template_arguments_reach_the_template(adds_bos):
    g = object.__new__(M.ChatGenerator)
    g.spec, g._tokenizer = M.MODELS["qwen3"], Tok(adds_bos)
    for _ in range(2):  # the temporary wrapper must be removed again
        text = g._format_causal_input("PROMPT")
        assert text.endswith("|PROMPT") and text.startswith("<s>") != adds_bos
        assert g._tokenizer.kw == {"enable_thinking": False}


def test_results_go_to_their_own_folder_and_planned_models_are_not_controls():
    assert D.OUT.name == "v4d" and D.OUT != D.STRONG
    assert len(M.PLANNED) == 4 and not any(M.MODELS[t].control for t in M.PLANNED)
    assert all(len(s.revision) == 40 for s in M.MODELS.values())


def test_a_model_that_was_not_run_can_only_make_holm_stricter():
    p = np.array([0.001, 0.02, 0.03, 0.2])
    assert (A.holm(np.r_[p, np.ones(12)])[:4] >= A.holm(p)).all()


def row(q, tag="qwen3", text="**Yes**", **made):
    m = M.MODELS[tag]
    made = dict(tag=tag, repo=m.repo, revision=m.revision, precision="bf16", gpu="T4", torch="2", transformers="4") | made
    o = {k: 0.0 for k in D.STATS} | {"raw_text": text}
    return dict(id=q["id"], made_by=made, out={c: dict(o) for c in D.R.prompts_for(q)}, samples_raw=[text] * 10, samples_cut=[False] * 10)


class FakeModel:
    """Answers depend only on the prompt and the seed."""

    calls = 0

    def generate_batch(self, items, batch_size):
        self.calls += len(items)
        return [{k: 1.0 for k in D.STATS} | {"raw_text": f"a{sum(map(len, c))}", "input_truncated": 0.0} for _, c, _ in items]

    def sample_raw(self, items, n, seed):
        return [[f"{seed + i}-{j}" for j in range(n)] for i in range(len(items))], [[False] * n for _ in items]


@pytest.fixture
def box(tmp_path, monkeypatch):
    """Results folder in a temporary place, with the real questions."""
    (tmp_path / "questions.jsonl").write_bytes((D.STRONG / "questions.jsonl").read_bytes())
    monkeypatch.setattr(D, "OUT", tmp_path)
    monkeypatch.setattr(D, "PULLED", tmp_path / "pulled")
    monkeypatch.setattr(D, "metadata", lambda tag, split, gen: row(D.questions("pilot")[0], tag)["made_by"])
    monkeypatch.delenv("V4D_DEADLINE", raising=False)
    return tmp_path


def write(path, rows):
    path.parent.mkdir(exist_ok=True)
    path.write_bytes("".join(json.dumps(r) + "\n" for r in rows).encode())


def test_c1_free_space_works_when_the_cache_folder_does_not_exist(tmp_path):
    assert D.free_gb(tmp_path / "no" / "such" / "folder") > 0


def test_c2_batches_fit_a_t4_for_every_prompt_length(monkeypatch):
    monkeypatch.setattr(M, "LAPTOP", False)
    g = object.__new__(M.ChatGenerator)
    g._tokenizer, g._format_causal_input = lambda n: {"input_ids": [0] * n}, lambda n: n
    lengths = list(range(200, 1901, 25))
    batches = g._plan_batches(lengths, 8)
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
    assert max(1.4e-8 * 32 * len(b) * max(lengths[i] for i in b) ** 2 for b in batches) < 3.0  # GiB; about 5 are free
    assert max(map(len, batches)) == 8


@pytest.mark.parametrize("raw,kind,want", [
    ("**Yes**", "boolean", "yes"), ("*No*", "boolean", "no"), ("1. yes", "boolean", "yes"), ("The answer is: yes", "boolean", "yes"),
    ("**Answer:** Yes", "boolean", "yes"), ("not enough information", "boolean", "unknown"), ("**unknown**", "boolean", "unknown"),
    ("", "boolean", "unknown"), ("**Paris**", "factoid", "Paris"), ("1. FC Koln", "factoid", "1. FC Koln"), ("M*A*S*H", "factoid", "M*A*S*H"),
])
def test_c3_formatting_is_not_read_as_a_refusal(raw, kind, want):
    assert M.parse(raw, kind, 24) == want


def test_c3_raw_text_is_stored_and_both_parsers_are_scored(box, monkeypatch):
    seen = []
    monkeypatch.setattr(D.R, "nli", lambda name, split: seen.append(name))
    monkeypatch.setattr(D.C, "semantic", lambda name: None)
    monkeypatch.setattr(D.R, "OUT", D.R.OUT)
    monkeypatch.setattr(D.C, "OUT", D.C.OUT)
    q = D.questions("pilot")[:3]
    assert "boolean" in {x["qtype"] for x in q}
    write(box / "gen_qwen3_raw_pilot.jsonl", [row(x) for x in q])
    D.score("qwen3", "pilot")
    assert seen == ["qwen3", "qwen3-origparse"]
    a, b = ({r["id"]: r for r in D.R.read_jsonl(box / f"gen_{n}_pilot.jsonl")} for n in seen)
    i = next(x["id"] for x in q if x["qtype"] == "boolean")
    assert (a[i]["out"]["nested_6"]["prediction"], b[i]["out"]["nested_6"]["prediction"]) == ("yes", "unknown")
    assert a[i]["out"]["nested_6"]["raw_text"] == "**Yes**" and len(a[i]["samples"]) == 3


def job_part(name):
    text = (ROOT / "experiments" / "v4d_kaggle_job.py").read_text(encoding="utf-8")
    space = {}
    exec(text[text.index(f"def {name}("): text.index("def main():")], space)
    return space[name]


def test_h2_a_killed_process_is_a_failure():
    done = lambda code: SimpleNamespace(wait=lambda: code)
    procs = [("oom", done(-9)), ("crash", done(1)), ("fine", done(0)), ("we_stopped_it", done(-15))]
    assert job_part("finish")(procs, {"we_stopped_it"}) == ["oom", "crash"]


def test_h3_resume_after_a_torn_line_equals_an_uninterrupted_run(box):
    path = box / "gen_qwen3_raw_pilot.jsonl"
    D.generate("qwen3", "pilot", 36, FakeModel())
    whole = path.read_bytes()
    path.write_bytes(whole[:-40])
    D.generate("qwen3", "pilot", 36, FakeModel())
    assert path.read_bytes() == whole and len(list(box.glob("*.torn*"))) == 1
    again = FakeModel()
    D.generate("qwen3", "pilot", 36, again)
    assert again.calls == 0
    path.write_bytes(b"{broken\n" + whole)
    with pytest.raises(json.JSONDecodeError):  # damage elsewhere is never skipped
        D.read_rows(path)


def test_a_deadline_stops_between_chunks_and_the_next_run_continues(box, monkeypatch):
    path = box / "gen_qwen3_raw_pilot.jsonl"
    D.generate("qwen3", "pilot", 24, FakeModel())
    whole = path.read_bytes()
    path.unlink()
    D.generate("qwen3", "pilot", 12, FakeModel())
    monkeypatch.setenv("V4D_DEADLINE", "1")
    D.generate("qwen3", "pilot", 24, FakeModel())
    assert len(D.read_rows(path)) == 12
    monkeypatch.delenv("V4D_DEADLINE")
    D.generate("qwen3", "pilot", 24, FakeModel())
    assert path.read_bytes() == whole


def test_h4_rows_from_another_model_setup_or_order_are_refused(box):
    q = D.questions("pilot")[:3]
    D.check_rows([row(x) for x in q], "qwen3", "pilot")
    bad = [[row(x, "qwen25new") for x in q], [row(q[0]), row(q[1], gpu="RTX")], [row(q[1]), row(q[0])], [row(q[0]), row(q[0])],
           [row(q[0], revision="0" * 40)]]
    for rows in bad:
        with pytest.raises(ValueError):
            D.check_rows(rows, "qwen3", "pilot")
    main = D.questions("main")[:1]
    with pytest.raises(ValueError):
        D.check_rows([row(main[0], precision="int8")], "qwen3", "main")


def test_h4_resuming_with_another_setup_is_refused(box):
    write(box / "gen_qwen3_raw_pilot.jsonl", [row(x, gpu="RTX") for x in D.questions("pilot")[:12]])
    with pytest.raises(ValueError):
        D.generate("qwen3", "pilot", 24, FakeModel())


def test_h5_main_questions_need_an_intact_lock(tmp_path):
    for n in K.LOCKED:
        (tmp_path / n).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / n).write_text(n)
    with pytest.raises(SystemExit):
        K.check(tmp_path)
    K.write(tmp_path)
    K.check(tmp_path)
    with pytest.raises(SystemExit):
        K.write(tmp_path)
    (tmp_path / K.LOCKED[0]).write_text("changed")
    with pytest.raises(SystemExit):
        K.check(tmp_path)
    (tmp_path / K.LOCK).write_text("")
    with pytest.raises(SystemExit):
        K.check(tmp_path)


def test_h5_every_way_to_main_questions_checks_the_lock(monkeypatch):
    import v4d_kaggle as G

    class Closed(Exception):
        pass

    def closed(root):
        raise Closed

    monkeypatch.setattr(K, "check", closed)
    for f in (lambda: D.generate("qwen3", "main", 0, FakeModel()), lambda: G.job(["qwen3"], "main", 0, 1), lambda: G.push(["qwen3"], "main", 0, 1)):
        with pytest.raises(Closed):
            f()


def test_h7_merge_accepts_only_a_valid_continuation(box):
    q, name = D.questions("pilot"), "gen_qwen3_raw_pilot.jsonl"
    write(box / name, [row(x) for x in q[:2]])
    write(box / "pulled" / name, [row(x) for x in q[:4]])
    D.merge("qwen3", "pilot")
    assert len(D.read_rows(box / name)) == 4
    for rows in ([row(x) for x in q[:3]], [row(x, text="other") for x in q[:6]]):  # shorter, or different answers
        write(box / "pulled" / name, rows)
        with pytest.raises(SystemExit):
            D.merge("qwen3", "pilot")
    assert len(D.read_rows(box / name)) == 4


def test_the_bundle_holds_every_locked_file_and_no_credentials():
    import v4d_kaggle as G

    assert set(K.LOCKED) <= set(G.FILES) and not any("token" in f and f != "uncertainty_rag/token_util.py" for f in G.FILES)
