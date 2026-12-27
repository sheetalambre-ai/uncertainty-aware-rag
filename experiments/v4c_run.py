"""v4c: weaker retrieval and ten-sample baseline (see V4C_PROTOCOL.md). GPU, offline, resumable.

  python experiments/v4c_run.py prepare
  python experiments/v4c_run.py weak --tag flan
  python experiments/v4c_run.py samples --tag flan
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import v4_run as R  # sets offline mode and sys.path

STRONG = R.OUT
OUT = R.ROOT / "results" / "v4c"
MODELS = {"flan": ("google/flan-t5-base", 8), "qwen": ("Qwen/Qwen2.5-1.5B-Instruct", 6)}
N_SAMPLES = 10
HOTPOT_TRAIN = 20000


def bm25(passages, queries, k, k1=1.5, b=0.75):
    """Top-k (indices, scores). Query terms count once; ties keep corpus order."""
    from sklearn.feature_extraction.text import CountVectorizer

    cv = CountVectorizer(token_pattern=r"(?u)\b\w+\b")
    X = cv.fit_transform(passages).tocsr().astype(np.float64)
    length = np.asarray(X.sum(1)).ravel()
    df = np.bincount(X.indices, minlength=X.shape[1])
    idf = np.log(1 + (len(passages) - df + 0.5) / (df + 0.5))
    row = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
    X.data = X.data * (k1 + 1) / (X.data + k1 * (1 - b + b * length[row] / length.mean())) * idf[X.indices]
    Q = (cv.transform(queries) > 0).astype(np.float64)
    top, val = [], []
    for i in range(0, len(queries), 100):
        S = (Q[i : i + 100] @ X.T).toarray()
        o = np.argsort(-S, axis=1, kind="stable")[:, :k]
        top.append(o)
        val.append(np.take_along_axis(S, o, 1))
    return np.vstack(top), np.vstack(val)


def train_passages(name):
    from datasets import load_dataset

    if name == "squad_v2":
        d = load_dataset("squad_v2", split="train")
        return [f"{t.replace('_', ' ')}: {R.cap(c)}" for t, c in dict.fromkeys(zip(d["title"], d["context"]))]
    if name == "boolq":
        return [R.cap(p) for p in dict.fromkeys(load_dataset("google/boolq", split="train")["passage"])]
    d = load_dataset("hotpot_qa", "fullwiki", split="train").select(range(HOTPOT_TRAIN))
    return [f"{t}: {R.cap(''.join(s))}" for c in d["context"] for t, s in zip(c["title"], c["sentences"])]


def prepare():
    old = [q for q in R.read_jsonl(STRONG / "questions.jsonl") if q["split"] == "main"]
    rows = []
    for name, (passages, qs) in R.load_corpora().items():
        gold = {q["id"]: set(q["gold"]) for q in qs}
        pool = list(dict.fromkeys(list(passages) + train_passages(name)))
        assert pool[: len(passages)] == list(passages)  # gold indices stay valid
        part = [dict(q) for q in old if q["dataset"] == name][: R.N_FIRST]
        top, val = bm25(pool, [q["q"] for q in part], R.K)
        for q, t, s in zip(part, top, val):
            q.update(passages=[pool[i] for i in t], is_gold=[int(i) in gold[q["id"]] for i in t],
                     rerank=[float(x) for x in s])
            rows.append(q)
        rec = [np.mean([any(q["is_gold"][:k]) for q in part if q["answerable"]]) for k in R.DEPTHS]
        print(name, "pool", len(pool), "recall@1/2/4/6", np.round(rec, 3), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "questions.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def causal_samples(gen, prompt, max_new, n, rng):
    """n ancestral T = 1 samples from one shared prefill (generate() would repeat the prompt n times)."""
    import torch

    tok, model = gen._tokenizer, gen._model
    ids = tok(gen._format_causal_input(prompt), return_tensors="pt").input_ids.to("cuda")
    eos = model.generation_config.eos_token_id
    eos = torch.tensor(eos if isinstance(eos, list) else [eos], device="cuda")
    with torch.no_grad():
        o = model(ids, use_cache=True)
        logits = o.logits[:, -1].float().expand(n, -1)
        past = tuple(tuple(t.repeat(n, 1, 1, 1) for t in layer) for layer in o.past_key_values)
        done, out = torch.zeros(n, dtype=torch.bool, device="cuda"), []
        for step in range(max_new):
            if torch.isnan(logits).any():
                raise FloatingPointError("NaN logits")
            nxt = torch.multinomial(torch.softmax(logits, -1), 1, generator=rng)
            nxt[done] = eos[0]
            done |= torch.isin(nxt[:, 0], eos)
            out.append(nxt)
            if done.all() or step == max_new - 1:
                break
            o = model(nxt, past_key_values=past, use_cache=True)
            past, logits = o.past_key_values, o.logits[:, -1].float()
    return tok.batch_decode(torch.cat(out, 1), skip_special_tokens=True)


def samples(tag, limit=0):
    import torch
    from uncertainty_rag.config import ExperimentConfig
    from uncertainty_rag.generator import SLMGenerator, build_prompt, finalize_prediction

    cfg = ExperimentConfig()
    cfg.max_input_tokens = 4096
    gen = SLMGenerator(MODELS[tag][0], cfg, cache=None)
    gen.load()
    path = OUT / f"samples10_{tag}.jsonl"
    done = {r["id"] for r in R.read_jsonl(path)}
    qs = {q["id"]: q for q in R.read_jsonl(STRONG / "questions.jsonl")}
    todo = [(i, qs[r["id"]]) for i, r in enumerate(R.read_jsonl(STRONG / f"gen_{tag}_main.jsonl"))]
    todo = [(i, q) for i, q in todo if q["id"] not in done][: limit or None]
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for n, (i, q) in enumerate(todo, 1):
            seed = R.SEED + 1_000_000 + 1000 * i  # per question, so a resumed run gives the same samples
            if gen._is_seq2seq:
                ans = gen.sample_batch([(q["q"], q["passages"], q["qtype"])], N_SAMPLES, seed=seed, batch_size=1)[0]
            else:
                mx = cfg.max_new_tokens_bool if q["qtype"] == "boolean" else cfg.max_new_tokens_extractive
                raw = causal_samples(gen, build_prompt(q["q"], q["passages"], q["qtype"]), mx, N_SAMPLES,
                                     torch.Generator("cuda").manual_seed(seed))
                ans = [finalize_prediction(t, q["qtype"], mx) for t in raw]
            f.write(json.dumps(dict(id=q["id"], samples=ans), ensure_ascii=False) + "\n")
            if n % 100 == 0 or n == len(todo):
                f.flush()
                print(f"samples {tag}: {n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)


def cluster_answers(answers, same):
    """Greedy clustering against the first member of each cluster; returns a label per answer."""
    reps, lab = [], []
    for a in answers:
        for j, r in enumerate(reps):
            if a == r or same(a, r):
                lab.append(j)
                break
        else:
            lab.append(len(reps))
            reps.append(a)
    return lab


def entropy(labels):
    p = np.bincount(labels) / len(labels)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def semantic(tag):
    """Write semantic entropy of the ten samples."""
    from uncertainty_rag.cache import SQLiteCache
    from uncertainty_rag.config import ExperimentConfig
    from uncertainty_rag.controls import squad_normalize
    from uncertainty_rag.grounding import NLIGrounder, _make_hypothesis
    from uncertainty_rag.metrics import is_abstention

    cfg = ExperimentConfig()
    cfg.batch_size_nli = 64
    g = NLIGrounder(cfg.nli_model, config=cfg, cache=SQLiteCache(str(R.ROOT / "cache" / "v4_gpu.sqlite")))
    qs = {q["id"]: q for q in R.read_jsonl(STRONG / "questions.jsonl")}
    recs = R.read_jsonl(OUT / f"samples10_{tag}.jsonl")
    canon = {r["id"]: ["<refusal>" if is_abstention(s) else (squad_normalize(s) or s) for s in r["samples"]] for r in recs}
    pairs = {}
    for i, a in canon.items():
        if qs[i]["qtype"] == "boolean":
            continue
        u = [x for x in dict.fromkeys(a) if x != "<refusal>"]
        for x in u:
            for y in u:
                if x != y:
                    pairs[(i, x, y)] = (_make_hypothesis(qs[i]["q"], x), _make_hypothesis(qs[i]["q"], y))
    keys = list(pairs)
    p = g._score_pairs([pairs[k] for k in keys]) if keys else np.zeros((0, 3))
    entails = {k: int(np.argmax(v)) == 0 for k, v in zip(keys, p)}
    with open(OUT / f"se10_{tag}.jsonl", "w", encoding="utf-8") as f:
        for i, a in canon.items():
            lab = cluster_answers(a, lambda x, y: entails.get((i, x, y), False) and entails.get((i, y, x), False))
            f.write(json.dumps(dict(id=i, labels=lab, se=entropy(lab))) + "\n")
    print(f"semantic {tag}: {len(keys)} pairs", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "weak", "samples"])
    ap.add_argument("--tag", choices=list(MODELS))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.stage == "prepare":
        prepare()
    elif a.stage == "weak":
        R.OUT = OUT
        model, bs = MODELS[a.tag]
        R.generate(model, a.tag, "main", 30, bs, a.limit)
        R.nli(a.tag, "main")
    else:
        samples(a.tag, a.limit)
        semantic(a.tag)
