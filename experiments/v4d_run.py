"""v4d: the v4 study on more model families (V4D_PROTOCOL.md). Resumable, one model at a time.

  <v4d python> experiments/v4d_run.py fetch    --tag qwen3    (internet)
  <v4d python> experiments/v4d_run.py generate --tag qwen3 [--split pilot --limit 12]
  python       experiments/v4d_run.py merge    --tag qwen3 [--split pilot]   validate rows pulled from Kaggle, then add them
  python       experiments/v4d_run.py score    --tag qwen3 [--split pilot]   (v4 environment, same NLI stack)

Main questions stay closed until the protocol is locked (v4d_lock.py). Rows keep the undecorated model text and say which model,
revision, precision and GPU made them; answers are parsed only when scoring.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import v4_run as R
import v4c_run as C
import v4d_lock
import v4d_models as M
from uncertainty_rag.config import ExperimentConfig

STRONG = R.ROOT / "results" / "v4"
OUT = R.ROOT / "results" / "v4d"
PULLED = R.ROOT / "results" / "v4d_kaggle" / "output"
CHUNK, BATCH, N_MAIN = 12, 8, 1200  # 1,200 = the first 400 main questions per dataset, as in v4
PATTERNS = ["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja"]
STATS = ["raw_text", "gen_nll", "gen_token_entropy", "gen_max_entropy", "gen_min_prob", "gen_logit_margin", "input_tokens", "generated_tokens"]


def free_gb(path):
    path = Path(path)
    while not path.exists():  # a new machine has no cache folder yet
        path = path.parent
    return shutil.disk_usage(path).free / 1e9


def fetch(tag):
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[k] = "0"
    from huggingface_hub import constants, snapshot_download

    constants.HF_HUB_OFFLINE = False
    s = M.MODELS[tag]
    if free_gb(constants.HF_HUB_CACHE) < s.gb + 3:
        sys.exit(f"{s.repo} needs {s.gb} GB plus 3 GB of headroom; {free_gb(constants.HF_HUB_CACHE):.1f} GB is free")
    print(snapshot_download(s.repo, revision=s.revision, allow_patterns=PATTERNS, max_workers=4))


def read_rows(path, repair=False):
    """Rows of a raw file. Only an incomplete LAST line (process killed while writing) is tolerated; `repair` cuts it off."""
    if not path.exists():
        return []
    data = path.read_bytes()
    lines = data.split(b"\n")
    rows = [json.loads(x) for x in lines[:-1]]  # damage anywhere else raises
    if lines[-1]:
        print(f"{path.name}: dropped an incomplete last line of {len(lines[-1])} bytes", flush=True)
        if repair:
            path.with_suffix(f".torn{int(time.time())}").write_bytes(lines[-1])
            path.write_bytes(data[: len(data) - len(lines[-1])])
    return rows


def questions(split, limit=0):
    """The study's questions in v4's order: datasets interleaved, so a partial run is still balanced."""
    by = {}
    for q in R.read_jsonl(OUT / "questions.jsonl"):
        if q["split"] == split:
            by.setdefault(q["dataset"], []).append(q)
    qs = [q for tup in zip(*by.values()) for q in tup]
    return qs[: limit or (N_MAIN if split == "main" else None)]


def check_rows(rows, tag, split):
    """Raise unless the rows come from this model and setup and are the study's questions in order, each once."""
    s = M.MODELS[tag]
    for r in rows:
        made = r["made_by"]
        if (made["tag"], made["repo"], made["revision"]) != (tag, s.repo, s.revision):
            raise ValueError(f"row {r['id']} was made by {made['tag']} ({made['repo']}), not {tag}")
        if len(r["samples_raw"]) != M.N_SAMPLES or len(r["out"]) != 10:
            raise ValueError(f"row {r['id']} is incomplete")
        if len(r.get("samples_cut", [])) != M.N_SAMPLES and (split == "main" or "samples_cut" in r):
            raise ValueError(f"row {r['id']} does not say which samples were cut off")  # the first pilot test predates this field
    setups = {(r["made_by"]["precision"], r["made_by"]["gpu"], r["made_by"]["torch"], r["made_by"]["transformers"]) for r in rows}
    if len(setups) > 1:
        raise ValueError(f"rows mix setups: {sorted(setups)}")
    if split == "main" and rows and rows[0]["made_by"]["precision"] != "bf16":
        raise ValueError("main rows must be uncompressed")
    if [r["id"] for r in rows] != [q["id"] for q in questions(split)[: len(rows)]]:
        raise ValueError("rows are repeated, out of order, or not this split's questions")


def metadata(tag, split, gen):
    import platform

    import torch
    import transformers

    s = M.MODELS[tag]
    gen.load()
    made = dict(tag=tag, repo=s.repo, revision=s.revision, precision=M.PRECISION, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                transformers=transformers.__version__)
    d = dict(made, licence=s.licence, attention=gen._model.config._attn_implementation, template_args=s.template,
             end_of_turn=s.end_of_turn, prompt_example=gen._format_causal_input("<PROMPT>"),
             decoding=dict(greedy=True, repetition_penalty=1.0, max_new_tokens=[gen.config.max_new_tokens_extractive,
                                                                              gen.config.max_new_tokens_bool]),
             sampling=dict(n=M.N_SAMPLES, temperature=1.0, top_p=1.0, top_k=0, base_seed=R.SEED),
             weights_gb=round(torch.cuda.memory_allocated() / 1e9, 2), python=platform.python_version())
    # One file per run: a resumed run never replaces an earlier record.
    (OUT / f"meta_{tag}_{split}_{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}.json").write_text(
        json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
    return made


def generate(tag, split, limit=0, gen=None):
    """v4's ten prompts per question and ten samples. V4D_DEADLINE (Unix time) ends the run cleanly between chunks."""
    if split == "main":
        v4d_lock.check(R.ROOT)
    path = OUT / f"gen_{tag}_raw_{split}.jsonl"
    old = read_rows(path, repair=True)
    check_rows(old, tag, split)
    qs = questions(split, limit)
    print(f"{tag}/{split}: {len(old)} done, {max(0, len(qs) - len(old))} to go", flush=True)
    if len(old) >= len(qs):
        return
    if gen is None:
        cfg = ExperimentConfig()
        cfg.max_input_tokens = 4096  # no prompt may be truncated; asserted below
        gen = M.ChatGenerator(tag, cfg)
    made = metadata(tag, split, gen)
    if old and any(old[0]["made_by"][k] != made[k] for k in made):
        raise ValueError(f"earlier rows were made by another setup: {old[0]['made_by']} vs {made}")
    t0, deadline = time.time(), float(os.environ.get("V4D_DEADLINE", "inf"))
    for start in range(len(old), len(qs), CHUNK):
        if time.time() > deadline:
            print(f"{tag}/{split}: time limit reached after {start} questions", flush=True)
            break
        part = qs[start : start + CHUNK]
        items, where = [], []
        for i, q in enumerate(part):
            for cond, idx in R.prompts_for(q).items():
                items.append((q["q"], [q["passages"][j] for j in idx], q["qtype"]))
                where.append((i, cond))
        outs = gen.generate_batch(items, batch_size=BATCH)
        assert not any(o["input_truncated"] for o in outs), "prompt truncated"
        samples, cut = gen.sample_raw([(q["q"], q["passages"], q["qtype"]) for q in part], M.N_SAMPLES, R.SEED + start)
        recs = [dict(id=q["id"], made_by=made, out={}, samples_raw=s, samples_cut=c) for q, s, c in zip(part, samples, cut)]
        for (i, cond), o in zip(where, outs):
            recs[i]["out"][cond] = {k: o[k] for k in STATS}
        with open(path, "ab") as f:
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs).encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        n, el = start + len(part), time.time() - t0
        print(f"{tag}/{split}: {n}/{len(qs)} {el:.0f}s eta {el / (n - len(old)) * (len(qs) - n):.0f}s", flush=True)


def merge(tag, split):
    """Add rows pulled from Kaggle. They must be valid and must continue the rows already here, byte for byte."""
    name = f"gen_{tag}_raw_{split}.jsonl"
    new, old = read_rows(PULLED / name), read_rows(OUT / name)
    if not new:
        sys.exit(f"no pulled rows for {tag}/{split}")
    check_rows(new, tag, split)
    if new[: len(old)] != old:
        sys.exit(f"{name}: pulled rows do not continue the {len(old)} rows already here; nothing was changed")
    tmp = OUT / (name + ".new")
    tmp.write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new).encode("utf-8"))
    os.replace(tmp, OUT / name)
    for f in PULLED.glob(f"meta_{tag}_{split}_*.json"):
        shutil.copy2(f, OUT / f.name)
    print(f"{name}: {len(old)} -> {len(new)} rows")


def score(tag, split):
    """Parse raw rows into v4-style files (three samples) and the ten-sample file, then run the v4 NLI steps.

    If v4's own parser would have read any answer differently, the same files are also written under `<tag>-origparse`.
    """
    R.OUT = C.OUT = OUT
    raw = read_rows(OUT / f"gen_{tag}_raw_{split}.jsonl")
    check_rows(raw, tag, split)
    if split == "main" and len(raw) != N_MAIN:
        sys.exit(f"{tag}: {len(raw)} of {N_MAIN} rows; finish generation first")
    qs, cfg = {q["id"]: q for q in questions(split)}, ExperimentConfig()

    def parsed(original):
        rows = []
        for r in raw:
            t = qs[r["id"]]["qtype"]
            f = lambda x: M.parse(x, t, cfg.max_new_tokens_bool if t == "boolean" else cfg.max_new_tokens_extractive, original)
            rows.append(dict(id=r["id"], model=r["made_by"]["repo"], out={c: o | {"prediction": f(o["raw_text"])} for c, o in r["out"].items()},
                             samples=[f(x) for x in r["samples_raw"]], samples_cut=r.get("samples_cut")))
        return rows

    main, orig = parsed(False), parsed(True)
    changed = sum(a["out"][c]["prediction"] != b["out"][c]["prediction"] for a, b in zip(main, orig) for c in a["out"])
    changed_samples = sum(x != y for a, b in zip(main, orig) for x, y in zip(a["samples"], b["samples"]))
    print(f"{tag}/{split}: v4's parser reads {changed} greedy and {changed_samples} sampled answers differently", flush=True)
    for name, rows in [(tag, main)] + ([(f"{tag}-origparse", orig)] if changed + changed_samples else []):
        with open(OUT / f"gen_{name}_{split}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps({k: v for k, v in r.items() if k != "samples_cut"} | {"samples": r["samples"][:3]}, ensure_ascii=False) + "\n" for r in rows)
        ten = name if split == "main" else f"{name}_{split}"
        with open(OUT / f"samples10_{ten}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(dict(id=r["id"], samples=r["samples"], samples_cut=r["samples_cut"]), ensure_ascii=False) + "\n" for r in rows)
        R.nli(name, split)
        C.semantic(ten)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["fetch", "generate", "merge", "score"])
    ap.add_argument("--tag", required=True, choices=list(M.MODELS))
    ap.add_argument("--split", default="pilot", choices=["pilot", "main"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.stage == "fetch":
        fetch(a.tag)
    elif a.stage == "generate":
        generate(a.tag, a.split, a.limit)
    else:
        dict(merge=merge, score=score)[a.stage](a.tag, a.split)
