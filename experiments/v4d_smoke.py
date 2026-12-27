"""Pilot-only smoke report to read by eye: format, stopping, refusals, parsing. Pilot rows never enter results.
  python experiments/v4d_smoke.py qwen3 [folder with raw rows]"""
import json
import sys
from pathlib import Path

import v4_run as R
import v4d_models as M
import v4d_run as D
from uncertainty_rag.controls import agreement, qa_f1
from uncertainty_rag.metrics import is_abstention

tag, folder = sys.argv[1], Path(sys.argv[2]) if len(sys.argv) > 2 else D.OUT
qs = {q["id"]: q for q in D.questions("pilot")}
raw = D.read_rows(folder / f"gen_{tag}_raw_pilot.jsonl")
D.check_rows(raw, tag, "pilot")
old = {r["id"]: r["out"]["nested_6"]["prediction"] for r in R.read_jsonl(D.STRONG / "gen_qwen_pilot.jsonl")}
meta = sorted(folder.glob(f"meta_{tag}_pilot_*.json"))[-1]
print(json.loads(meta.read_text(encoding="utf-8"))["prompt_example"].encode("ascii", "backslashreplace").decode())
print(raw[0]["made_by"])
cap = lambda r: 8 if qs[r["id"]]["qtype"] == "boolean" else 24
P = lambda r, x, original=False: M.parse(x, qs[r["id"]]["qtype"], cap(r), original)
a6 = [P(r, r["out"]["nested_6"]["raw_text"]) for r in raw]
every = [(r, o) for r in raw for o in r["out"].values()]
print("rows", len(raw), "| refusals", sum(map(is_abstention, a6)),
      "| mean F1", round(sum(qa_f1(a, qs[r["id"]]["golds"], qs[r["id"]]["answerable"]) for a, r in zip(a6, raw)) / len(raw), 3),
      "| share at token limit", round(sum(o["generated_tokens"] >= cap(r) for r, o in every) / len(every), 3),
      "| empty", sum(not o["raw_text"].strip() for _, o in every),
      "| read differently by v4's parser", sum(P(r, o["raw_text"]) != P(r, o["raw_text"], True) for r, o in every), "of", len(every))
print("refused though the text is more than a refusal:", sorted({ascii(o["raw_text"]) for r, o in every if is_abstention(P(r, o["raw_text"]))
                                                                and len(o["raw_text"].split()) > 1})[:10])
print("a6 vs sample agreement", round(sum(agreement(a, P(r, s)) for a, r in zip(a6, raw) for s in r["samples_raw"]) / (10 * len(raw)), 3),
      "| same a6 as v4 Qwen", sum(agreement(a, old[r["id"]], soft=False) for a, r in zip(a6, raw)), "of", len(raw))
for a, r in zip(a6, raw):
    o = r["out"]
    print(ascii([qs[r["id"]]["golds"][:1], "raw a6:", o["nested_6"]["raw_text"], "parsed:", a, "raw a1:", o["nested_1"]["raw_text"], "s:", sorted(set(r["samples_raw"]))[:3]]))
