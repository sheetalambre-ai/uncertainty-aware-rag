"""v4 matched-perturbation study: data, retrieval, generation and NLI (GPU, offline, resumable).

Usage:
  python experiments/v4_run.py prepare
  python experiments/v4_run.py generate --model google/flan-t5-base --tag flan --split pilot
  python experiments/v4_run.py nli --tag flan --split main
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.update(HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from uncertainty_rag.config import ExperimentConfig
from uncertainty_rag.controls import control_orders
from uncertainty_rag.metrics import is_abstention

OUT = ROOT / "results" / "v4"
DEPTHS = [1, 2, 4, 6]
K = 6
N_CONTROL = 3
MAX_WORDS = 220
SEED = 20261225
N_PILOT, N_MAIN = 30, 600
N_FIRST = 400  # main questions per dataset used by the first study


def cap(text: str) -> str:
    return " ".join(str(text).split()[:MAX_WORDS])


def load_corpora():
    """dataset -> (passages, questions); a question lists the indices of its gold passages."""
    from datasets import load_dataset

    out = {}
    ds = load_dataset("squad_v2", split="validation")
    pid, passages, qs = {}, [], []
    for r in ds:
        if r["context"] not in pid:
            pid[r["context"]] = len(passages)
            passages.append(f"{r['title'].replace('_', ' ')}: {cap(r['context'])}")
        golds = sorted(set(r["answers"]["text"]))
        qs.append(dict(id=r["id"], q=r["question"].strip(), golds=golds, answerable=bool(golds),
                       qtype="factoid", cluster=r["title"], gold=[pid[r["context"]]]))
    out["squad_v2"] = (passages, qs)

    ds = load_dataset("google/boolq", split="validation")
    pid, passages, qs = {}, [], []
    for i, r in enumerate(ds):
        if r["passage"] not in pid:
            pid[r["passage"]] = len(passages)
            passages.append(cap(r["passage"]))
        qs.append(dict(id=f"boolq-{i}", q=r["question"].strip().capitalize() + "?",
                       golds=["yes" if r["answer"] else "no"], answerable=True, qtype="boolean",
                       cluster=f"p{pid[r['passage']]}", gold=[pid[r["passage"]]]))
    out["boolq"] = (passages, qs)

    ds = load_dataset("hotpot_qa", "fullwiki", split="validation")
    pid, passages, by_title, qs = {}, [], {}, []
    for r in ds:
        for title, sents in zip(r["context"]["title"], r["context"]["sentences"]):
            text = f"{title}: {cap(''.join(sents))}"
            if text not in pid:
                pid[text] = len(passages)
                by_title[title] = len(passages)
                passages.append(text)
    for r in ds:
        titles = sorted(set(r["supporting_facts"]["title"]))
        qs.append(dict(id=r["id"], q=r["question"].strip(), golds=[r["answer"]], answerable=True,
                       qtype="factoid", cluster=r["id"], n_support=len(titles),
                       gold=[by_title[t] for t in titles if t in by_title]))
    # Yes/no items need another prompt, and choosing it from the gold label would leak the label.
    qs = [q for q in qs if q["golds"][0].strip().lower() not in ("yes", "no")]
    out["hotpotqa"] = (passages, qs)
    # Gold strings that read as a refusal ("None", "unclear") cannot be scored unambiguously.
    return {d: (p, [q for q in qs if not any(is_abstention(g) for g in q["golds"])])
            for d, (p, qs) in out.items()}


def choose(dataset, qs):
    rng = np.random.default_rng([SEED, len(dataset)])
    need = N_PILOT + N_MAIN
    if dataset == "squad_v2":
        half = [[i for i, q in enumerate(qs) if q["answerable"] == a] for a in (True, False)]
        half = [rng.permutation(h)[: need // 2] for h in half]
        idx = [int(i) for pair in zip(*half) for i in pair]
    else:
        idx = [int(i) for i in rng.permutation(len(qs))[:need]]
    return [dict(qs[i], split="pilot" if j < N_PILOT else "main") for j, i in enumerate(idx)]


def prepare():
    import torch
    from huggingface_hub import snapshot_download
    from sentence_transformers import CrossEncoder, SentenceTransformer

    cfg = ExperimentConfig()
    enc = SentenceTransformer(snapshot_download(cfg.embed_model, local_files_only=True), device="cuda").half()
    rer = CrossEncoder(snapshot_download(cfg.rerank_model, local_files_only=True), device="cuda", max_length=512)
    rng = np.random.default_rng(SEED)
    rows = []
    for name, (passages, all_qs) in load_corpora().items():
        t0 = time.time()
        qs = choose(name, all_qs)
        emb = enc.encode(passages, batch_size=128, convert_to_tensor=True, normalize_embeddings=True)
        qe = enc.encode(["Represent this sentence for searching relevant passages: " + q["q"] for q in qs],
                        batch_size=128, convert_to_tensor=True, normalize_embeddings=True)
        top = torch.topk(qe @ emb.T, 50, dim=1).indices.cpu().numpy()
        pairs = [(q["q"], passages[j]) for q, t in zip(qs, top) for j in t]
        sc = np.asarray(rer.predict(pairs, batch_size=128, show_progress_bar=False)).reshape(len(qs), 50)
        for q, t, s in zip(qs, top, sc):
            order = np.argsort(-s, kind="stable")[:K]
            ids = [int(t[o]) for o in order]
            subsets, perms = control_orders(K, DEPTHS[:-1], N_CONTROL, rng)
            q.update(dataset=name, passages=[passages[i] for i in ids], is_gold=[i in q["gold"] for i in ids],
                     rerank=[float(s[o]) for o in order], subsets=subsets, perms=perms)
            q["n_gold_in_corpus"] = len(q.pop("gold"))
            rows.append(q)
        print(f"{name}: corpus={len(passages)} eligible={len(all_qs)} kept={len(qs)} "
              f"clusters={len({q['cluster'] for q in qs})} {time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "questions.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def read_jsonl(path):
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def prompts_for(q):
    """Condition name -> passage indices, in prompt order."""
    d = {f"nested_{k}": list(range(k)) for k in DEPTHS}
    d.update({f"subset_{k}": s for k, s in zip(DEPTHS, q["subsets"])})
    d.update({f"perm_{i}": p for i, p in enumerate(q["perms"])})
    return d


def generate(model, tag, split, chunk, batch_size, limit):
    from uncertainty_rag.generator import SLMGenerator

    cfg = ExperimentConfig()
    cfg.max_input_tokens = 4096  # no prompt may be truncated; asserted below
    gen = SLMGenerator(model, cfg, cache=None)
    path = OUT / f"gen_{tag}_{split}.jsonl"
    done = {r["id"] for r in read_jsonl(path)}
    # "confirm" = the main questions per dataset that the first study (first 400) never used.
    qs = [q for q in read_jsonl(OUT / "questions.jsonl") if q["split"] == split.replace("confirm", "main")]
    # Interleave datasets so that a partial run is still balanced.
    by = {}
    for q in qs:
        by.setdefault(q["dataset"], []).append(q)
    if split == "confirm":
        by = {d: v[N_FIRST:] for d, v in by.items()}
    qs = [q for tup in zip(*by.values()) for q in tup]
    if limit:
        qs = qs[:limit]
    qs = [q for q in qs if q["id"] not in done]
    print(f"{tag}/{split}: {len(done)} done, {len(qs)} to go", flush=True)
    keep = ["prediction", "gen_nll", "gen_token_entropy", "gen_max_entropy", "gen_min_prob",
            "gen_logit_margin", "input_tokens", "generated_tokens"]
    t0 = time.time()
    for start in range(0, len(qs), chunk):
        part = qs[start : start + chunk]
        items, where = [], []
        for i, q in enumerate(part):
            for cond, idx in prompts_for(q).items():
                items.append((q["q"], [q["passages"][j] for j in idx], q["qtype"]))
                where.append((i, cond))
        outs = gen.generate_batch(items, batch_size=batch_size)
        assert not any(o["input_truncated"] for o in outs), "prompt truncated"
        full = [(q["q"], q["passages"], q["qtype"]) for q in part]
        samples = gen.sample_batch(full, N_CONTROL, temperature=1.0, seed=SEED + start + len(done),
                                   batch_size=max(1, batch_size // 2))
        recs = [dict(id=q["id"], model=model, out={}, samples=s) for q, s in zip(part, samples)]
        for (i, cond), o in zip(where, outs):
            recs[i]["out"][cond] = {k: o[k] for k in keep}
        with open(path, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
        n = start + len(part)
        el = time.time() - t0
        print(f"{tag}/{split}: {n}/{len(qs)} {el:.0f}s eta {el / n * (len(qs) - n):.0f}s", flush=True)


def nli(tag, split):
    from uncertainty_rag.cache import SQLiteCache
    from uncertainty_rag.grounding import NLIGrounder

    qs = {q["id"]: q for q in read_jsonl(OUT / "questions.jsonl")}
    recs = read_jsonl(OUT / f"gen_{tag}_{split}.jsonl")
    cfg = ExperimentConfig()
    cfg.batch_size_nli = 32
    g = NLIGrounder(cfg.nli_model, config=cfg, cache=SQLiteCache(str(ROOT / "cache" / "v4_gpu.sqlite")))
    items = [(qs[r["id"]]["q"], r["out"][f"nested_{k}"]["prediction"], qs[r["id"]]["passages"][:k])
             for r in recs for k in DEPTHS]
    res = g.score_batch(items)
    with open(OUT / f"nli_{tag}_{split}.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(recs):
            row = {str(k): {n: v for n, v in res[i * len(DEPTHS) + j].items() if n != "nli_latency_ms"}
                   for j, k in enumerate(DEPTHS)}
            f.write(json.dumps(dict(id=r["id"], nli=row)) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "generate", "nli"])
    ap.add_argument("--model")
    ap.add_argument("--tag")
    ap.add_argument("--split", default="main", choices=["pilot", "main", "confirm"])
    ap.add_argument("--chunk", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.stage == "prepare":
        prepare()
    elif a.stage == "generate":
        generate(a.model, a.tag, a.split, a.chunk, a.batch_size, a.limit)
    else:
        nli(a.tag, a.split)
