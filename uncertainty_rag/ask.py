"""Answer a question from your own text files and check the answer against the top passage alone.

  python -m uncertainty_rag.ask --docs examples/docs "When did the observatory open?"

The check costs one extra short generation. The study found that it does about as well as following the answer through every
retrieval depth (README.md). It ranks answers by risk; it does not prove that an answer is right.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from uncertainty_rag.config import ExperimentConfig
from uncertainty_rag.controls import agreement
from uncertainty_rag.metrics import is_abstention

DEPTH = 6  # passages behind the main answer, as in the study
MAX_WORDS = 220  # passage length limit, as in the study
SUFFIXES = {".txt", ".md"}
# Share of wrong answers among the study's unused questions: (same answer as from the top passage, any difference).
# Recomputed from data/v4_scores.csv by tests/test_ask.py. Benchmark figures: do not read them as rates for your documents.
STUDY_ERROR = {"google/flan-t5-base": (0.333, 0.667), "Qwen/Qwen2.5-1.5B-Instruct": (0.327, 0.695)}


@dataclass
class Checked:
    question: str
    answer: str
    top_passage_answer: str
    agreement: float  # token F1 between the two answers, 0 to 1
    status: str  # "agrees", "differs" or "no answer"
    sources: List[str]
    truncated: bool


def read_passages(folder: Path) -> List[Dict[str, str]]:
    """Paragraphs of every .txt and .md file; long ones are split so that no text is dropped."""
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUFFIXES and p.is_file())
    out = []
    for f in files:
        name = f.relative_to(folder).as_posix()
        text = f.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
        for para in text.split("\n\n"):
            words = para.split()
            if not words or para.lstrip().startswith("#") and "\n" not in para.strip():
                continue  # blank, or a heading on its own
            for i in range(0, len(words), MAX_WORDS):
                out.append({"title": name, "text": " ".join(words[i : i + MAX_WORDS])})
    return out


def check_answer(question: str, passages: Sequence[str], generator, yes_no: bool = False) -> Tuple[Dict, Dict, float, str]:
    """Generate from all passages and from the first one alone. Returns (full, top, agreement, status)."""
    kind = "boolean" if yes_no else "factoid"
    full, top = generator.generate_batch([(question, list(passages), kind), (question, list(passages[:1]), kind)])
    a, b = full["prediction"], top["prediction"]
    score = agreement(a, b)
    status = "no answer" if is_abstention(a) else "agrees" if score == 1 else "differs"
    return full, top, score, status


def ask(question: str, passages: List[Dict[str, str]], retriever, generator, yes_no: bool = False) -> Checked:
    if not question.strip():
        raise ValueError("the question is empty")
    if not passages:
        raise ValueError("no text found: the folder needs .txt or .md files with at least one paragraph")
    pool = retriever.retrieve(question, passages, use_full_passages=True)
    chosen, names = pool.chunks[:DEPTH], pool.chunk_titles[:DEPTH]
    full, top, score, status = check_answer(question, chosen, generator, yes_no)
    return Checked(question, full["prediction"], top["prediction"], round(score, 3), status,
                   names, bool(full.get("input_truncated") or top.get("input_truncated")))


def render(r: Checked, model: str) -> str:
    lines = [f"Answer:             {r.answer}", f"Top passage alone:  {r.top_passage_answer}", f"Agreement:          {r.agreement:.2f}"]
    if r.status == "no answer":
        lines.append("Check:              the model found no answer in the passages")
    else:
        lines.append("Check:              " + ("same answer from the top passage" if r.status == "agrees" else "answers differ: verify before use"))
        if model in STUDY_ERROR:
            rate = STUDY_ERROR[model][r.status == "differs"]
            lines.append(f"In the study:       {rate:.0%} of answers in this group were wrong (benchmark questions, not your documents)")
    lines.append("Passages, best first: " + ", ".join(r.sources))
    if r.truncated:
        lines.append("Warning: the prompt was cut to fit the model")
    return "\n".join(lines)


def main(argv: Sequence[str] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m uncertainty_rag.ask", description=__doc__.splitlines()[0])
    ap.add_argument("question")
    ap.add_argument("--docs", type=Path, required=True, help="folder with .txt or .md files")
    ap.add_argument("--model", default="google/flan-t5-base", help="Hugging Face model (default: %(default)s)")
    ap.add_argument("--yes-no", action="store_true", help="the question expects yes or no")
    ap.add_argument("--offline", action="store_true", help="use only models that are already downloaded")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    a = ap.parse_args(argv)
    if not a.docs.is_dir():
        ap.error(f"not a folder: {a.docs}")

    from uncertainty_rag.generator import SLMGenerator
    from uncertainty_rag.retriever import HybridRetriever

    cfg = ExperimentConfig(offline=a.offline, final_topk=DEPTH, max_input_tokens=4096)
    try:
        r = ask(a.question, read_passages(a.docs), HybridRetriever(cfg), SLMGenerator(a.model, cfg), a.yes_no)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except OSError as e:
        hint = " Run once without --offline to download the models." if a.offline else ""
        print(f"error: could not load a model or file: {e}.{hint}", file=sys.stderr)
        return 1
    print(json.dumps(asdict(r), ensure_ascii=False, indent=2) if a.json else render(r, a.model))
    return 0


if __name__ == "__main__":
    sys.exit(main())
