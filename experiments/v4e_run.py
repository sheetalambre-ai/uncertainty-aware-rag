"""Generate the anchored answers for experiments/V4E_PROTOCOL.md. Needs results/v4 and a GPU; resumable.

  python experiments/v4e_run.py check flan      regenerate pilot answers and compare them with the stored ones
  python experiments/v4e_run.py generate flan   (then qwen; one at a time, both do not fit in 6 GB)
"""
from __future__ import annotations

import json
import sys
import zlib

import numpy as np

import v4_run as R
from uncertainty_rag.controls import squad_normalize

OUT = R.ROOT / "results" / "v4e"
MODELS = {"flan": ("google/flan-t5-base", 8), "qwen": ("Qwen/Qwen2.5-1.5B-Instruct", 6)}
SEED, CHUNK, DEPTH = 20261227, 30, 6
KEEP = ("prediction", "input_tokens")


def anchored_sets(qid: str) -> list[list[int]]:
    """Passage indices for sizes 2 and 4: the top passage plus random others, nested, never equal to the nested prefix."""
    rng = np.random.default_rng([SEED, zlib.crc32(qid.encode())])
    while True:
        p = [int(i) for i in rng.permutation(np.arange(1, DEPTH))]
        two, four = sorted([0, p[0]]), sorted([0, *p[:3]])
        if two != [0, 1] and four != [0, 1, 2, 3]:
            return [two, four]


def generator(model):
    from uncertainty_rag.generator import SLMGenerator

    cfg = R.ExperimentConfig()
    cfg.max_input_tokens = 4096  # no prompt may be truncated; asserted below
    return SLMGenerator(model, cfg, cache=None)


def answer(gen, batch, prompts):
    """prompts: [(question row, passage indices)] -> generator outputs, none truncated."""
    outs = gen.generate_batch([(q["q"], [q["passages"][i] for i in ix], q["qtype"]) for q, ix in prompts], batch_size=batch)
    assert not any(o["input_truncated"] for o in outs), "prompt truncated"
    return outs


def questions(pilot):
    return [q for q in R.read_jsonl(R.OUT / "questions.jsonl") if (q["split"] == "pilot") == pilot]


def check(tag):
    model, batch = MODELS[tag]
    qs = {q["id"]: q for q in questions(pilot=True)}
    old = R.read_jsonl(R.OUT / f"gen_{tag}_pilot.jsonl")
    todo = [(r, k) for r in old for k in (2, 4)]
    outs = answer(generator(model), batch, [(qs[r["id"]], range(k)) for r, k in todo])
    same = [squad_normalize(o["prediction"]) == squad_normalize(r["out"][f"nested_{k}"]["prediction"]) for o, (r, k) in zip(outs, todo)]
    print(f"{tag}: {sum(same)} of {len(same)} stored pilot answers reproduced")


def generate(tag):
    model, batch = MODELS[tag]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"gen_{tag}.jsonl"
    done = {r["id"] for r in R.read_jsonl(path)}
    by = {}
    for q in questions(pilot=False):
        by.setdefault(q["dataset"], []).append(q)
    todo = [q for t in zip(*by.values()) for q in t if q["id"] not in done]  # interleaved, so a partial run stays balanced
    print(f"{tag}: {len(done)} done, {len(todo)} to go", flush=True)
    gen = generator(model) if todo else None
    for s in range(0, len(todo), CHUNK):
        part = todo[s : s + CHUNK]
        outs = answer(gen, batch, [(q, ix) for q in part for ix in anchored_sets(q["id"])])
        rows = []
        for i, q in enumerate(part):
            two, four = outs[2 * i : 2 * i + 2]
            rows.append({"id": q["id"], "model": model, "sets": anchored_sets(q["id"]),
                         "out": {"anchored_2": {k: two[k] for k in KEEP}, "anchored_4": {k: four[k] for k in KEEP}}})
        with open(path, "a", encoding="utf-8") as f:
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"{tag}: {len(done) + s + len(part)}/{len(done) + len(todo)}", flush=True)


if __name__ == "__main__":
    {"check": check, "generate": generate}[sys.argv[1]](sys.argv[2])
