"""Audited, license-verified multi-dataset loader with full passages, provenance, & grouped splits.

All datasets use verified permissive licenses:
  - rajpurkar/squad_v2 (CC BY-SA 4.0)
  - hotpot_qa fullwiki train/validation (CC BY-SA 4.0)
  - google/boolq validation (CC BY-SA 3.0)

Key guarantees:
  1. Preserves full evidence passages (default max_words=320, no answer-dropping truncation).
  2. Explicitly marks `is_supporting: bool` (aliased as `is_gold`) on each passage.
  3. Unanswerable SQuAD v2 questions have ZERO supporting passages (`is_supporting=False` for all).
  4. HotpotQA fullwiki evaluates QA EM/F1 against the gold answer string (`is_answerable=True`)
     while tracking `evidence_sufficient` (`num_supporting_present >= 2`) separately.
  5. `split_grouped_dev_cal_test` groups strictly by `group_key` (article title for SQuAD v2,
     question ID for HotpotQA/BoolQ) so zero questions or article clusters leak across splits.
"""

from __future__ import annotations

import hashlib
import os
import random
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

from uncertainty_rag.cache import SQLiteCache

DATASET_LICENSES: Dict[str, Dict[str, str]] = {
    "squad_v2": {
        "source": "rajpurkar/squad_v2 (validation)",
        "license": "CC BY-SA 4.0",
    },
    "hotpotqa_multihop": {
        "source": "hotpot_qa fullwiki (train, 2/2 supporting facts in context)",
        "license": "CC BY-SA 4.0",
    },
    "hotpotqa_fullwiki": {
        "source": "hotpot_qa fullwiki (validation, stratified 0/1/2 supporting facts)",
        "license": "CC BY-SA 4.0",
    },
    "boolq": {
        "source": "google/boolq (validation)",
        "license": "CC BY-SA 3.0",
    },
}


def clean_text(text: Optional[str], max_words: int = 320) -> str:
    if text is None:
        return ""
    words = " ".join(str(text).replace("\n", " ").split()).split()
    if max_words > 0 and len(words) > max_words:
        words = words[:max_words]
    return " ".join(words)


def _stable_ctx_key(title: str, ctx: str) -> str:
    """Process-deterministic paragraph key (replaces salted Python hash())."""
    digest = hashlib.sha1(ctx.encode("utf-8")).hexdigest()[:8]
    return f"{title}::{digest}"


def _norm_contains(answer: str, text: str) -> bool:
    a = re.sub(r"\W+", " ", str(answer).lower()).strip()
    t = re.sub(r"\W+", " ", str(text).lower()).strip()
    return bool(a) and (a in t)


def detect_query_type(question: str) -> str:
    q = question.lower().strip()
    if any(w in q for w in ("compare", "difference", "versus", "same ", "both ")):
        return "comparison"
    if q.startswith(
        (
            "is ",
            "are ",
            "was ",
            "were ",
            "do ",
            "does ",
            "did ",
            "can ",
            "could ",
            "has ",
            "have ",
            "had ",
            "will ",
            "would ",
            "should ",
        )
    ):
        return "boolean"
    if any(w in q for w in ("why", "how")):
        return "reasoning"
    if any(w in q for w in ("when", "year", "date")):
        return "temporal"
    return "factoid"


def _select_hard_negatives(
    question: str,
    exclude_titles: set,
    pool_items: List[Tuple[str, str]],
    bm25: BM25Okapi,
    n_negatives: int,
    rng: np.random.Generator,
    pool_embs: Optional[np.ndarray] = None,
    query_emb: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Select BM25 (+ optional dense) hard negative passages excluding supporting titles."""
    q_toks = question.lower().split()
    bm25_scores = np.asarray(bm25.get_scores(q_toks), dtype=np.float32)

    if pool_embs is not None and query_emb is not None and len(pool_embs) == len(pool_items):
        dense_scores = pool_embs @ query_emb
        b_z = (bm25_scores - bm25_scores.mean()) / (float(bm25_scores.std()) + 1e-6)
        d_z = (dense_scores - dense_scores.mean()) / (float(dense_scores.std()) + 1e-6)
        combined = 0.5 * b_z + 0.5 * d_z
    else:
        combined = bm25_scores

    ranked = np.argsort(-combined)
    negs: List[Dict[str, Any]] = []
    seen_texts = set()
    for idx in ranked:
        title, text = pool_items[int(idx)]
        if title in exclude_titles or text in seen_texts or not text:
            continue
        seen_texts.add(text)
        negs.append({"title": title, "text": text, "is_supporting": False, "is_gold": False})
        if len(negs) >= n_negatives:
            break

    if len(negs) < n_negatives:
        order = rng.permutation(len(pool_items))
        for idx in order:
            title, text = pool_items[int(idx)]
            if title in exclude_titles or text in seen_texts or not text:
                continue
            seen_texts.add(text)
            negs.append({"title": title, "text": text, "is_supporting": False, "is_gold": False})
            if len(negs) >= n_negatives:
                break

    return negs


def _make_dataset_env(offline: bool) -> None:
    if offline:
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"


def _maybe_encode_pool(
    texts: List[str],
    embed_fn,
    cache: Optional[SQLiteCache],
    model_name: str,
) -> Optional[np.ndarray]:
    if embed_fn is None or not texts:
        return None
    if cache is not None:
        return cache.get_or_compute_embeddings(model_name, texts, embed_fn)
    return np.asarray(embed_fn(texts), dtype=np.float32)


def load_squad_v2_all(
    n_total: int = 100,
    n_negatives: int = 11,
    max_words: int = 320,
    seed: int = 42,
    offline: bool = True,
    embed_fn=None,
    cache: Optional[SQLiteCache] = None,
    embed_model_name: str = "BAAI/bge-small-en-v1.5",
) -> List[Dict[str, Any]]:
    """Load stratified 50/50 answerable/unanswerable SQuAD v2 validation examples."""
    _make_dataset_env(offline)
    from datasets import load_dataset

    ds = load_dataset("squad_v2", split="validation")
    rng = np.random.default_rng(seed)

    ans_rows = []
    unans_rows = []
    title_to_text: Dict[str, str] = {}
    for row in ds:
        ctx = clean_text(row["context"], max_words=max_words)
        if not ctx:
            continue
        title = str(row["title"])
        ctx_key = _stable_ctx_key(title, ctx)
        title_to_text.setdefault(ctx_key, ctx)
        if len(row["answers"]["text"]) > 0:
            ans_rows.append((row, ctx, ctx_key))
        else:
            unans_rows.append((row, ctx, ctx_key))

    n_ans = n_total // 2
    n_unans = n_total - n_ans
    sel_ans = [ans_rows[int(i)] for i in rng.permutation(len(ans_rows))[:n_ans]]
    sel_unans = [unans_rows[int(i)] for i in rng.permutation(len(unans_rows))[:n_unans]]

    pool_keys = list(title_to_text.keys())
    rng.shuffle(pool_keys)
    pool_keys = pool_keys[:1200]
    pool_items = [(k, title_to_text[k]) for k in pool_keys]
    bm25 = BM25Okapi([t.lower().split() for _, t in pool_items])
    pool_embs = _maybe_encode_pool([t for _, t in pool_items], embed_fn, cache, embed_model_name)

    combined = [(it, True) for it in sel_ans] + [(it, False) for it in sel_unans]
    q_embs = (
        _maybe_encode_pool(
            [it[0]["question"] for it, _ in combined], embed_fn, cache, embed_model_name
        )
        if pool_embs is not None
        else None
    )

    examples: List[Dict[str, Any]] = []
    for i, ((row, orig_ctx, ctx_key), is_ans) in enumerate(combined):
        q = clean_text(row["question"], max_words=64)
        q_emb = q_embs[i] if q_embs is not None else None
        # Exclude ALL passages from the same Wikipedia article as hard negatives
        art_prefix = f"{row['title']}::"
        excl = {k for k in pool_keys if k.startswith(art_prefix)} | {ctx_key, row["title"]}
        negs = _select_hard_negatives(
            q,
            exclude_titles=excl,
            pool_items=pool_items,
            bm25=bm25,
            n_negatives=n_negatives,
            rng=rng,
            pool_embs=pool_embs,
            query_emb=q_emb,
        )
        # Adversarial paragraph stays in pool for unanswerables, STRICTLY marked is_supporting=False
        own_passage = {
            "title": ctx_key,
            "text": orig_ctx,
            "is_supporting": bool(is_ans),
            "is_gold": bool(is_ans),
        }
        contexts = [own_passage] + negs
        random.Random(seed * 10000 + i).shuffle(contexts)
        answers = (
            list(dict.fromkeys(clean_text(a, 64) for a in row["answers"]["text"]))
            if is_ans
            else ["unknown"]
        )
        examples.append(
            {
                "id": f"squad_v2_{row['id']}",
                "group_key": f"squad_v2::{row['title']}",
                "dataset": "squad_v2",
                "question": q,
                "answers": answers,
                "is_answerable": bool(is_ans),
                "evidence_sufficient": bool(is_ans),
                "contexts": contexts,
                "supporting_titles": [ctx_key] if is_ans else [],
                "gold_titles": [ctx_key] if is_ans else [],
                "num_supporting_present": 1 if is_ans else 0,
                "num_gold_present": 1 if is_ans else 0,
                "query_type": detect_query_type(q),
                "source": DATASET_LICENSES["squad_v2"]["source"],
                "license": DATASET_LICENSES["squad_v2"]["license"],
            }
        )
    return examples


def _build_hotpot_example(
    row: Dict[str, Any], dataset_tag: str, max_words: int, seed: int
) -> Dict[str, Any]:
    titles = row["context"]["title"]
    sent_groups = row["context"]["sentences"]
    sf_titles = list(dict.fromkeys(row["supporting_facts"]["title"]))
    sf_set = set(sf_titles)

    contexts: List[Dict[str, Any]] = []
    matched_titles: List[str] = []
    for title, sents in zip(titles, sent_groups):
        text = clean_text(" ".join(sents), max_words=max_words)
        if not text:
            continue
        is_sup = title in sf_set
        if is_sup and title not in matched_titles:
            matched_titles.append(str(title))
        contexts.append(
            {
                "title": str(title),
                "text": text,
                "is_supporting": bool(is_sup),
                "is_gold": bool(is_sup),
            }
        )

    random.Random(seed).shuffle(contexts)
    n_sup = len(matched_titles)
    q = clean_text(row["question"], max_words=96)
    ans = clean_text(row["answer"], max_words=64)
    # Keep is_answerable=True so QA EM/F1 evaluates against gold answer string cleanly;
    # track evidence_sufficient separately for partial-retrieval/abstention analysis.
    return {
        "id": f"{dataset_tag}_{row['id']}",
        "group_key": f"hotpotqa::{row['id']}",
        "dataset": dataset_tag,
        "question": q,
        "answers": [ans],
        "is_answerable": True,
        "evidence_sufficient": bool(n_sup >= 2),
        "contexts": contexts,
        "supporting_titles": matched_titles,
        "gold_titles": matched_titles,
        "all_supporting_titles": sf_titles,
        "num_supporting_present": int(n_sup),
        "num_gold_present": int(n_sup),
        "hop_type": str(row.get("type", "unknown")),
        "level": str(row.get("level", "unknown")),
        "query_type": detect_query_type(q),
        "source": DATASET_LICENSES[dataset_tag]["source"],
        "license": DATASET_LICENSES[dataset_tag]["license"],
    }


def load_hotpotqa_multihop_all(
    n_total: int = 100,
    max_words: int = 320,
    seed: int = 42,
    offline: bool = True,
) -> List[Dict[str, Any]]:
    """Load HotpotQA fullwiki train examples where all 2 supporting passages are present."""
    _make_dataset_env(offline)
    from datasets import load_dataset

    ds = load_dataset("hotpot_qa", "fullwiki", split="train")
    rng = np.random.default_rng(seed)
    scan_idx = rng.permutation(len(ds))[: max(n_total * 5, 3000)]

    examples: List[Dict[str, Any]] = []
    for i in scan_idx:
        row = ds[int(i)]
        sf_set = set(row["supporting_facts"]["title"])
        ctx_set = set(row["context"]["title"])
        if len(sf_set) >= 2 and sf_set.issubset(ctx_set):
            ex = _build_hotpot_example(row, "hotpotqa_multihop", max_words, seed + len(examples))
            if ex["num_supporting_present"] >= 2:
                examples.append(ex)
                if len(examples) >= n_total:
                    break
    return examples


def load_hotpotqa_fullwiki_all(
    n_total: int = 100,
    max_words: int = 320,
    seed: int = 42,
    offline: bool = True,
) -> List[Dict[str, Any]]:
    """Load HotpotQA fullwiki validation stratified across 0, 1, and 2 supporting passages."""
    _make_dataset_env(offline)
    from datasets import load_dataset

    ds = load_dataset("hotpot_qa", "fullwiki", split="validation")
    rng = np.random.default_rng(seed)

    buckets: Dict[int, List[Dict[str, Any]]] = {0: [], 1: [], 2: []}
    for row in ds:
        sf_set = set(row["supporting_facts"]["title"])
        ctx_set = set(row["context"]["title"])
        n_match = min(len(sf_set & ctx_set), 2)
        buckets[n_match].append(row)

    base = n_total // 3
    rem = n_total % 3
    targets = {0: base, 1: base + (1 if rem > 0 else 0), 2: base + (1 if rem > 1 else 0)}
    examples: List[Dict[str, Any]] = []
    for k in (0, 1, 2):
        rows = buckets[k]
        perm = rng.permutation(len(rows))
        for j in perm[: min(targets[k], len(rows))]:
            examples.append(
                _build_hotpot_example(
                    rows[int(j)], "hotpotqa_fullwiki", max_words, seed * 31 + k * 997 + int(j)
                )
            )
    return examples


def load_boolq_all(
    n_total: int = 100,
    n_negatives: int = 11,
    max_words: int = 320,
    seed: int = 42,
    offline: bool = True,
    embed_fn=None,
    cache: Optional[SQLiteCache] = None,
    embed_model_name: str = "BAAI/bge-small-en-v1.5",
) -> List[Dict[str, Any]]:
    """Load BoolQ validation set stratified by yes/no with BM25/dense hard negatives."""
    _make_dataset_env(offline)
    from datasets import load_dataset

    ds = load_dataset("google/boolq", split="validation")
    rng = np.random.default_rng(seed)

    yes_rows, no_rows = [], []
    pool_items: List[Tuple[str, str]] = []
    for idx, row in enumerate(ds):
        passage = clean_text(row["passage"], max_words=max_words)
        if not passage:
            continue
        title = f"boolq_p_{idx}"
        pool_items.append((title, passage))
        if bool(row["answer"]):
            yes_rows.append((idx, row, title, passage))
        else:
            no_rows.append((idx, row, title, passage))

    pool_subset = pool_items[:1200]
    bm25 = BM25Okapi([t.lower().split() for _, t in pool_subset])
    pool_embs = _maybe_encode_pool([t for _, t in pool_subset], embed_fn, cache, embed_model_name)

    n_yes = n_total // 2
    n_no = n_total - n_yes
    combined = [(yes_rows[int(i)], "yes") for i in rng.permutation(len(yes_rows))[:n_yes]] + [
        (no_rows[int(i)], "no") for i in rng.permutation(len(no_rows))[:n_no]
    ]
    q_embs = (
        _maybe_encode_pool(
            [it[1]["question"] for it, _ in combined], embed_fn, cache, embed_model_name
        )
        if pool_embs is not None
        else None
    )

    examples: List[Dict[str, Any]] = []
    for i, ((idx, row, title, passage), ans_str) in enumerate(combined):
        q = clean_text(row["question"], max_words=64)
        if not q.endswith("?"):
            q = q + "?"
        q_emb = q_embs[i] if q_embs is not None else None
        negs = _select_hard_negatives(
            q,
            exclude_titles={title},
            pool_items=pool_subset,
            bm25=bm25,
            n_negatives=n_negatives,
            rng=rng,
            pool_embs=pool_embs,
            query_emb=q_emb,
        )
        contexts = [{"title": title, "text": passage, "is_supporting": True, "is_gold": True}] + negs
        random.Random(seed * 5000 + i).shuffle(contexts)
        examples.append(
            {
                "id": f"boolq_{idx}",
                "group_key": f"boolq::{idx}",
                "dataset": "boolq",
                "question": q,
                "answers": [ans_str],
                "is_answerable": True,
                "evidence_sufficient": True,
                "contexts": contexts,
                "supporting_titles": [title],
                "gold_titles": [title],
                "num_supporting_present": 1,
                "num_gold_present": 1,
                "query_type": "boolean",
                "source": DATASET_LICENSES["boolq"]["source"],
                "license": DATASET_LICENSES["boolq"]["license"],
            }
        )
    return examples


def load_benchmark_corpus(
    n_per_dataset: int = 100,
    max_words: int = 320,
    seed: int = 42,
    offline: bool = True,
    embed_fn=None,
    cache: Optional[SQLiteCache] = None,
    embed_model_name: str = "BAAI/bge-small-en-v1.5",
) -> List[Dict[str, Any]]:
    """Load all 4 verified datasets with full passages and explicit provenance."""
    out: List[Dict[str, Any]] = []
    out.extend(
        load_squad_v2_all(
            n_total=n_per_dataset,
            max_words=max_words,
            seed=seed,
            offline=offline,
            embed_fn=embed_fn,
            cache=cache,
            embed_model_name=embed_model_name,
        )
    )
    out.extend(
        load_hotpotqa_multihop_all(
            n_total=n_per_dataset,
            max_words=max_words,
            seed=seed + 100,
            offline=offline,
        )
    )
    out.extend(
        load_hotpotqa_fullwiki_all(
            n_total=n_per_dataset,
            max_words=max_words,
            seed=seed + 200,
            offline=offline,
        )
    )
    out.extend(
        load_boolq_all(
            n_total=n_per_dataset,
            max_words=max_words,
            seed=seed + 300,
            offline=offline,
            embed_fn=embed_fn,
            cache=cache,
            embed_model_name=embed_model_name,
        )
    )
    return out


def _group_primary_stratum(ds_name: str, items: Sequence[Dict[str, Any]]) -> str:
    if ds_name == "squad_v2":
        ans_frac = sum(1 for e in items if e["is_answerable"]) / max(len(items), 1)
        return "ans" if ans_frac >= 0.5 else "unans"
    if ds_name == "hotpotqa_fullwiki":
        return f"sup_{int(items[0].get('num_supporting_present', 0))}"
    if ds_name == "boolq":
        return str(items[0]["answers"][0]) if items[0].get("answers") else "unknown"
    return "all"


def _allocate_counts(n: int, dev_f: float, cal_f: float) -> Tuple[int, int, int]:
    if n <= 0:
        return 0, 0, 0
    if n == 1:
        return 0, 0, 1
    if n == 2:
        return 1, 0, 1
    n_dev = max(1, int(round(n * dev_f)))
    n_cal = max(1, int(round(n * cal_f)))
    if n_dev + n_cal >= n:
        if n_dev >= n_cal and n_dev > 1:
            n_dev = n - n_cal - 1
        else:
            n_cal = max(1, n - n_dev - 1)
    n_test = n - n_dev - n_cal
    if n_test < 1:
        if n_dev > 1:
            n_dev -= 1
            n_test += 1
        elif n_cal > 1:
            n_cal -= 1
            n_test += 1
    return n_dev, n_cal, n_test


def split_grouped_dev_cal_test(
    examples: Sequence[Dict[str, Any]],
    dev_frac: float = 0.30,
    cal_frac: float = 0.20,
    test_frac: float = 0.50,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Stratified-by-(dataset, stratum) split strictly grouped by `group_key` (zero group leakage)."""
    total_f = dev_frac + cal_frac + test_frac
    dev_f = dev_frac / total_f
    cal_f = cal_frac / total_f

    by_ds_group: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for ex in examples:
        by_ds_group[ex["dataset"]][ex["group_key"]].append(ex)

    dev, cal, test = [], [], []
    rng = random.Random(seed)
    for ds_name in sorted(by_ds_group.keys()):
        by_stratum: Dict[str, List[str]] = defaultdict(list)
        for gk, items in sorted(by_ds_group[ds_name].items()):
            st = _group_primary_stratum(ds_name, items)
            by_stratum[st].append(gk)
        for st in sorted(by_stratum.keys()):
            gkeys = sorted(by_stratum[st])
            rng.shuffle(gkeys)
            n_dev, n_cal, _ = _allocate_counts(len(gkeys), dev_f, cal_f)
            for k in gkeys[:n_dev]:
                dev.extend(by_ds_group[ds_name][k])
            for k in gkeys[n_dev : n_dev + n_cal]:
                cal.extend(by_ds_group[ds_name][k])
            for k in gkeys[n_dev + n_cal :]:
                test.extend(by_ds_group[ds_name][k])

    # Hard assertion: zero group_key or id overlap
    g_dev = {e["group_key"] for e in dev}
    g_cal = {e["group_key"] for e in cal}
    g_test = {e["group_key"] for e in test}
    assert not (g_dev & g_cal), "Leakage between dev and cal groups!"
    assert not (g_dev & g_test), "Leakage between dev and test groups!"
    assert not (g_cal & g_test), "Leakage between cal and test groups!"
    return dev, cal, test


def validate_zero_split_leakage(
    dev: Sequence[Dict[str, Any]],
    cal: Sequence[Dict[str, Any]],
    test: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Assert and summarize zero ID, group, supporting-passage, and pool-distractor leakage."""
    splits = {"dev": list(dev), "cal": list(cal), "test": list(test)}
    id_sets = {k: {e["id"] for e in v} for k, v in splits.items()}
    gk_sets = {k: {e["group_key"] for e in v} for k, v in splits.items()}
    sup_sets = {
        k: {c["text"] for e in v for c in e["contexts"] if c.get("is_supporting", False)}
        for k, v in splits.items()
    }
    neg_sets = {
        k: {c["text"] for e in v for c in e["contexts"] if not c.get("is_supporting", False)}
        for k, v in splits.items()
    }

    report: Dict[str, Any] = {
        "n_dev": len(dev),
        "n_cal": len(cal),
        "n_test": len(test),
        "pairs": {},
        "by_dataset": {},
    }
    for a, b in (("dev", "cal"), ("dev", "test"), ("cal", "test")):
        id_ov = len(id_sets[a] & id_sets[b])
        gk_ov = len(gk_sets[a] & gk_sets[b])
        sup_sup = len(sup_sets[a] & sup_sets[b])
        sup_in_b_neg = len(sup_sets[a] & neg_sets[b])
        b_sup_in_a_neg = len(sup_sets[b] & neg_sets[a])
        assert id_ov == 0, f"ID leakage between {a} and {b}: {id_ov}"
        assert gk_ov == 0, f"Group leakage between {a} and {b}: {gk_ov}"
        assert sup_sup == 0, f"Supporting passage overlap between {a} and {b}: {sup_sup}"
        assert sup_in_b_neg == 0, f"Supporting passage from {a} appears as negative in {b}: {sup_in_b_neg}"
        assert b_sup_in_a_neg == 0, f"Supporting passage from {b} appears as negative in {a}: {b_sup_in_a_neg}"
        report["pairs"][f"{a}_{b}"] = {
            "id_overlap": id_ov,
            "group_overlap": gk_ov,
            "sup_sup_overlap": sup_sup,
            "sup_a_in_neg_b": sup_in_b_neg,
            "sup_b_in_neg_a": b_sup_in_a_neg,
        }

    all_ds = sorted({e["dataset"] for e in list(dev) + list(cal) + list(test)})
    for ds in all_ds:
        ds_neg = {
            k: {c["text"] for e in v if e["dataset"] == ds for c in e["contexts"] if not c.get("is_supporting", False)}
            for k, v in splits.items()
        }
        ds_rep = {}
        for a, b in (("dev", "cal"), ("dev", "test"), ("cal", "test")):
            ov = len(ds_neg[a] & ds_neg[b])
            if ds in ("squad_v2", "boolq"):
                assert ov == 0, f"Distractor passage overlap in {ds} between {a} and {b}: {ov}"
            ds_rep[f"{a}_{b}_neg_overlap"] = ov
        report["by_dataset"][ds] = ds_rep
    return report


def _load_squad_v2_split_isolated(
    n_total: int = 100,
    n_negatives: int = 11,
    max_words: int = 320,
    dev_frac: float = 0.30,
    cal_frac: float = 0.20,
    test_frac: float = 0.50,
    seed: int = 42,
    offline: bool = True,
    embed_fn=None,
    cache: Optional[SQLiteCache] = None,
    embed_model_name: str = "BAAI/bge-small-en-v1.5",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split-first SQuAD v2 loader: articles AND negative pools are strictly disjoint across splits."""
    _make_dataset_env(offline)
    from datasets import load_dataset

    ds = load_dataset("squad_v2", split="validation")
    rng = np.random.default_rng(seed)

    rows_by_art: Dict[str, List[Tuple[Any, str, str, bool]]] = defaultdict(list)
    seen_texts_global: Dict[str, str] = {}
    for row in ds:
        ctx = clean_text(row["context"], max_words=max_words)
        if not ctx:
            continue
        title = str(row["title"])
        # Deduplicate exact paragraph text across articles to prevent cross-split text reuse
        if ctx in seen_texts_global and seen_texts_global[ctx] != title:
            continue
        seen_texts_global[ctx] = title
        ctx_key = _stable_ctx_key(title, ctx)
        is_ans = len(row["answers"]["text"]) > 0
        rows_by_art[title].append((row, ctx, ctx_key, is_ans))

    all_arts = sorted(rows_by_art.keys())
    art_rng = np.random.default_rng(seed)
    art_perm = [all_arts[int(i)] for i in art_rng.permutation(len(all_arts))]
    total_f = dev_frac + cal_frac + test_frac
    dev_f, cal_f = dev_frac / total_f, cal_frac / total_f
    a_dev, a_cal, _ = _allocate_counts(len(art_perm), dev_f, cal_f)
    split_arts = {
        "dev": set(art_perm[:a_dev]),
        "cal": set(art_perm[a_dev : a_dev + a_cal]),
        "test": set(art_perm[a_dev + a_cal :]),
    }

    n_dev, n_cal, n_test = _allocate_counts(n_total, dev_f, cal_f)
    split_targets = {"dev": n_dev, "cal": n_cal, "test": n_test}

    out: Dict[str, List[Dict[str, Any]]] = {"dev": [], "cal": [], "test": []}
    for sp_idx, sp in enumerate(("dev", "cal", "test")):
        sp_rng = np.random.default_rng(seed + 17 * (sp_idx + 1))
        ans_rows, unans_rows = [], []
        pool_map: Dict[str, str] = {}
        for art in sorted(split_arts[sp]):
            for row, ctx, ctx_key, is_ans in rows_by_art[art]:
                pool_map.setdefault(ctx_key, ctx)
                if is_ans:
                    ans_rows.append((row, ctx, ctx_key))
                else:
                    unans_rows.append((row, ctx, ctx_key))

        tgt = split_targets[sp]
        n_ans = tgt // 2
        n_unans = tgt - n_ans
        sel_ans = [ans_rows[int(i)] for i in sp_rng.permutation(len(ans_rows))[:n_ans]]
        sel_unans = [unans_rows[int(i)] for i in sp_rng.permutation(len(unans_rows))[:n_unans]]

        pool_keys = sorted(pool_map.keys())
        sp_rng.shuffle(pool_keys)
        pool_keys = pool_keys[:400]
        # Ensure own-article passages are still valid pool keys if needed, excluded per question below
        pool_items = [(k, pool_map[k]) for k in pool_keys]
        bm25 = BM25Okapi([t.lower().split() for _, t in pool_items])
        pool_embs = _maybe_encode_pool([t for _, t in pool_items], embed_fn, cache, embed_model_name)

        combined = [(it, True) for it in sel_ans] + [(it, False) for it in sel_unans]
        q_embs = (
            _maybe_encode_pool(
                [it[0]["question"] for it, _ in combined], embed_fn, cache, embed_model_name
            )
            if pool_embs is not None
            else None
        )

        for i, ((row, orig_ctx, ctx_key), is_ans) in enumerate(combined):
            q = clean_text(row["question"], max_words=64)
            q_emb = q_embs[i] if q_embs is not None else None
            art_prefix = f"{row['title']}::"
            excl = {k for k in pool_keys if k.startswith(art_prefix)} | {ctx_key, row["title"]}
            negs = _select_hard_negatives(
                q,
                exclude_titles=excl,
                pool_items=pool_items,
                bm25=bm25,
                n_negatives=n_negatives,
                rng=sp_rng,
                pool_embs=pool_embs,
                query_emb=q_emb,
            )
            own_passage = {
                "title": ctx_key,
                "text": orig_ctx,
                "is_supporting": bool(is_ans),
                "is_gold": bool(is_ans),
            }
            contexts = [own_passage] + negs
            random.Random(seed * 10000 + sp_idx * 1000 + i).shuffle(contexts)
            answers = (
                list(dict.fromkeys(clean_text(a, 64) for a in row["answers"]["text"]))
                if is_ans
                else ["unknown"]
            )
            out[sp].append(
                {
                    "id": f"squad_v2_{row['id']}",
                    "group_key": f"squad_v2::{row['title']}",
                    "dataset": "squad_v2",
                    "question": q,
                    "answers": answers,
                    "is_answerable": bool(is_ans),
                    "evidence_sufficient": bool(is_ans),
                    "contexts": contexts,
                    "supporting_titles": [ctx_key] if is_ans else [],
                    "gold_titles": [ctx_key] if is_ans else [],
                    "num_supporting_present": 1 if is_ans else 0,
                    "num_gold_present": 1 if is_ans else 0,
                    "query_type": detect_query_type(q),
                    "source": DATASET_LICENSES["squad_v2"]["source"],
                    "license": DATASET_LICENSES["squad_v2"]["license"],
                }
            )
    return out["dev"], out["cal"], out["test"]


def _load_boolq_split_isolated(
    n_total: int = 100,
    n_negatives: int = 11,
    max_words: int = 320,
    dev_frac: float = 0.30,
    cal_frac: float = 0.20,
    test_frac: float = 0.50,
    seed: int = 42,
    offline: bool = True,
    embed_fn=None,
    cache: Optional[SQLiteCache] = None,
    embed_model_name: str = "BAAI/bge-small-en-v1.5",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split-first BoolQ loader: unique passages AND negative pools are strictly disjoint across splits."""
    _make_dataset_env(offline)
    from datasets import load_dataset

    ds = load_dataset("google/boolq", split="validation")
    rows_all: List[Tuple[int, Any, str, str]] = []
    seen_passages: Dict[str, int] = {}
    for idx, row in enumerate(ds):
        passage = clean_text(row["passage"], max_words=max_words)
        if not passage:
            continue
        # Group identical passages so duplicate BoolQ passages can never cross splits
        canon = seen_passages.setdefault(passage, idx)
        title = f"boolq_p_{idx}"
        rows_all.append((idx, row, title, passage))

    # Partition by canonical passage text group so duplicates never cross splits
    by_text: Dict[str, List[Tuple[int, Any, str, str]]] = defaultdict(list)
    for item in rows_all:
        by_text[item[3]].append(item)
    unique_texts = sorted(by_text.keys())
    rng = np.random.default_rng(seed + 300)
    perm_texts = [unique_texts[int(i)] for i in rng.permutation(len(unique_texts))]

    total_f = dev_frac + cal_frac + test_frac
    dev_f, cal_f = dev_frac / total_f, cal_frac / total_f
    t_dev, t_cal, _ = _allocate_counts(len(perm_texts), dev_f, cal_f)
    split_texts = {
        "dev": perm_texts[:t_dev],
        "cal": perm_texts[t_dev : t_dev + t_cal],
        "test": perm_texts[t_dev + t_cal :],
    }

    n_dev, n_cal, n_test = _allocate_counts(n_total, dev_f, cal_f)
    split_targets = {"dev": n_dev, "cal": n_cal, "test": n_test}

    out: Dict[str, List[Dict[str, Any]]] = {"dev": [], "cal": [], "test": []}
    for sp_idx, sp in enumerate(("dev", "cal", "test")):
        sp_rng = np.random.default_rng(seed + 300 + 23 * (sp_idx + 1))
        yes_rows, no_rows = [], []
        pool_all: List[Tuple[str, str]] = []
        for p_txt in split_texts[sp]:
            group_items = by_text[p_txt]
            pool_all.append((group_items[0][2], p_txt))
            for idx, row, title, passage in group_items:
                if bool(row["answer"]):
                    yes_rows.append((idx, row, title, passage))
                else:
                    no_rows.append((idx, row, title, passage))

        tgt = split_targets[sp]
        n_yes = tgt // 2
        n_no = tgt - n_yes
        combined = [(yes_rows[int(i)], "yes") for i in sp_rng.permutation(len(yes_rows))[:n_yes]] + [
            (no_rows[int(i)], "no") for i in sp_rng.permutation(len(no_rows))[:n_no]
        ]

        sp_rng.shuffle(pool_all)
        pool_subset = pool_all[:400]
        bm25 = BM25Okapi([t.lower().split() for _, t in pool_subset])
        pool_embs = _maybe_encode_pool([t for _, t in pool_subset], embed_fn, cache, embed_model_name)
        q_embs = (
            _maybe_encode_pool(
                [it[1]["question"] for it, _ in combined], embed_fn, cache, embed_model_name
            )
            if pool_embs is not None
            else None
        )

        for i, ((idx, row, title, passage), ans_str) in enumerate(combined):
            q = clean_text(row["question"], max_words=64)
            if not q.endswith("?"):
                q = q + "?"
            q_emb = q_embs[i] if q_embs is not None else None
            negs = _select_hard_negatives(
                q,
                exclude_titles={title},
                pool_items=pool_subset,
                bm25=bm25,
                n_negatives=n_negatives,
                rng=sp_rng,
                pool_embs=pool_embs,
                query_emb=q_emb,
            )
            # Guard against duplicate passage text appearing as its own negative
            negs = [ng for ng in negs if ng["text"] != passage]
            contexts = [{"title": title, "text": passage, "is_supporting": True, "is_gold": True}] + negs
            random.Random(seed * 5000 + sp_idx * 500 + i).shuffle(contexts)
            out[sp].append(
                {
                    "id": f"boolq_{idx}",
                    "group_key": f"boolq::{seen_passages[passage]}",
                    "dataset": "boolq",
                    "question": q,
                    "answers": [ans_str],
                    "is_answerable": True,
                    "evidence_sufficient": True,
                    "contexts": contexts,
                    "supporting_titles": [title],
                    "gold_titles": [title],
                    "num_supporting_present": 1,
                    "num_gold_present": 1,
                    "query_type": "boolean",
                    "source": DATASET_LICENSES["boolq"]["source"],
                    "license": DATASET_LICENSES["boolq"]["license"],
                }
            )
    return out["dev"], out["cal"], out["test"]


def load_and_split_benchmark_corpus(
    n_per_dataset: int = 100,
    max_words: int = 320,
    dev_frac: float = 0.30,
    cal_frac: float = 0.20,
    test_frac: float = 0.50,
    seed: int = 42,
    offline: bool = True,
    embed_fn=None,
    cache: Optional[SQLiteCache] = None,
    embed_model_name: str = "BAAI/bge-small-en-v1.5",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load all 4 datasets with STRICT split-isolated negative pools and zero-leakage validation."""
    sq_d, sq_c, sq_t = _load_squad_v2_split_isolated(
        n_total=n_per_dataset,
        max_words=max_words,
        dev_frac=dev_frac,
        cal_frac=cal_frac,
        test_frac=test_frac,
        seed=seed,
        offline=offline,
        embed_fn=embed_fn,
        cache=cache,
        embed_model_name=embed_model_name,
    )
    bq_d, bq_c, bq_t = _load_boolq_split_isolated(
        n_total=n_per_dataset,
        max_words=max_words,
        dev_frac=dev_frac,
        cal_frac=cal_frac,
        test_frac=test_frac,
        seed=seed,
        offline=offline,
        embed_fn=embed_fn,
        cache=cache,
        embed_model_name=embed_model_name,
    )
    hm_all = load_hotpotqa_multihop_all(n_total=n_per_dataset, max_words=max_words, seed=seed + 100, offline=offline)
    hf_all = load_hotpotqa_fullwiki_all(n_total=n_per_dataset, max_words=max_words, seed=seed + 200, offline=offline)
    # Verify no shared HotpotQA question IDs across train(multihop) and validation(fullwiki)
    hm_ids = {e["group_key"] for e in hm_all}
    hf_ids = {e["group_key"] for e in hf_all}
    assert not (hm_ids & hf_ids), f"Overlap between hotpotqa_multihop and hotpotqa_fullwiki: {len(hm_ids & hf_ids)}"

    hm_d, hm_c, hm_t = split_grouped_dev_cal_test(hm_all, dev_frac=dev_frac, cal_frac=cal_frac, test_frac=test_frac, seed=seed)
    hf_d, hf_c, hf_t = split_grouped_dev_cal_test(hf_all, dev_frac=dev_frac, cal_frac=cal_frac, test_frac=test_frac, seed=seed)

    dev = sq_d + hm_d + hf_d + bq_d
    cal = sq_c + hm_c + hf_c + bq_c
    test = sq_t + hm_t + hf_t + bq_t
    validate_zero_split_leakage(dev, cal, test)
    return dev, cal, test


def validate_dataset_integrity(examples: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Audit dataset loaders strictly; returns per-dataset summary and asserts invariants."""
    by_ds: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ex in examples:
        by_ds[ex["dataset"]].append(ex)

    rows: List[Dict[str, Any]] = []
    for ds_name in sorted(by_ds.keys()):
        items = by_ds[ds_name]
        assert len(items) > 0, f"Dataset {ds_name} returned 0 rows!"
        n_ans = sum(1 for e in items if e["is_answerable"])
        n_unans = len(items) - n_ans
        n_suff = sum(1 for e in items if e.get("evidence_sufficient", e["is_answerable"]))
        empty_ctx = sum(1 for e in items for c in e["contexts"] if not str(c.get("text", "")).strip())
        unans_with_sup = sum(
            1
            for e in items
            if (not e["is_answerable"]) and any(c.get("is_supporting", False) for c in e["contexts"])
        )
        # Answer containment in supporting passages (for extractive answerable datasets)
        extractive_checks = []
        for e in items:
            if e["is_answerable"] and e.get("query_type") != "boolean" and e.get("num_supporting_present", 0) > 0:
                if ds_name == "squad_v2":
                    sup_text = " ".join(c["text"] for c in e["contexts"] if c.get("is_supporting", False))
                    hit = any(_norm_contains(a, sup_text) for a in e["answers"])
                    extractive_checks.append(float(hit))
                elif ds_name == "hotpotqa_multihop" and e["answers"][0].lower() not in ("yes", "no"):
                    sup_text = " ".join(c["text"] for c in e["contexts"] if c.get("is_supporting", False))
                    hit = _norm_contains(e["answers"][0], sup_text)
                    extractive_checks.append(float(hit))

        ans_in_sup = float(np.mean(extractive_checks)) if extractive_checks else float("nan")
        mean_passages = float(np.mean([len(e["contexts"]) for e in items]))
        mean_words = float(np.mean([len(c["text"].split()) for e in items for c in e["contexts"]]))
        n_groups = len({e["group_key"] for e in items})

        assert empty_ctx == 0, f"Dataset {ds_name} contains {empty_ctx} empty passages!"
        assert unans_with_sup == 0, f"Dataset {ds_name} has {unans_with_sup} unanswerables labeled supporting!"

        meta = DATASET_LICENSES.get(ds_name, {"source": "unknown", "license": "unknown"})
        rows.append(
            {
                "dataset": ds_name,
                "n_examples": len(items),
                "n_groups": n_groups,
                "n_answerable": n_ans,
                "n_unanswerable": n_unans,
                "n_evidence_sufficient": n_suff,
                "empty_passages": empty_ctx,
                "unans_with_supporting": unans_with_sup,
                "mean_passages": round(mean_passages, 2),
                "mean_passage_words": round(mean_words, 1),
                "answer_in_supporting_rate": round(ans_in_sup, 4) if not np.isnan(ans_in_sup) else None,
                "source": meta["source"],
                "license": meta["license"],
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Backwards-compatible wrappers for existing tests / scripts
# ---------------------------------------------------------------------------

def load_squad_v2(
    n_cal: int = 50,
    n_test: int = 100,
    n_negatives: int = 11,
    max_words: int = 320,
    seed: int = 42,
    offline: bool = True,
    embed_fn=None,
    cache: Optional[SQLiteCache] = None,
    embed_model_name: str = "BAAI/bge-small-en-v1.5",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    all_ex = load_squad_v2_all(n_total=n_cal + n_test, n_negatives=n_negatives, max_words=max_words, seed=seed, offline=offline, embed_fn=embed_fn, cache=cache, embed_model_name=embed_model_name)
    ans = [e for e in all_ex if e["is_answerable"]]
    unans = [e for e in all_ex if not e["is_answerable"]]
    cal_a = n_cal // 2
    cal_u = n_cal - cal_a
    cal = ans[:cal_a] + unans[:cal_u]
    test = ans[cal_a:] + unans[cal_u:]
    return cal, test


def load_hotpotqa_multihop(n_cal: int = 50, n_test: int = 100, max_words: int = 320, seed: int = 42, offline: bool = True):
    all_ex = load_hotpotqa_multihop_all(n_total=n_cal + n_test, max_words=max_words, seed=seed, offline=offline)
    return all_ex[:n_cal], all_ex[n_cal : n_cal + n_test]


def load_hotpotqa_partial(n_cal: int = 50, n_test: int = 100, max_words: int = 320, seed: int = 42, offline: bool = True):
    all_ex = load_hotpotqa_fullwiki_all(n_total=n_cal + n_test, max_words=max_words, seed=seed, offline=offline)
    return all_ex[:n_cal], all_ex[n_cal : n_cal + n_test]


def load_boolq(
    n_cal: int = 50,
    n_test: int = 100,
    n_negatives: int = 11,
    max_words: int = 320,
    seed: int = 42,
    offline: bool = True,
    embed_fn=None,
    cache: Optional[SQLiteCache] = None,
    embed_model_name: str = "BAAI/bge-small-en-v1.5",
):
    all_ex = load_boolq_all(n_total=n_cal + n_test, n_negatives=n_negatives, max_words=max_words, seed=seed, offline=offline, embed_fn=embed_fn, cache=cache, embed_model_name=embed_model_name)
    yes = [e for e in all_ex if e["answers"][0] == "yes"]
    no = [e for e in all_ex if e["answers"][0] == "no"]
    cy = n_cal // 2
    cn = n_cal - cy
    return yes[:cy] + no[:cn], yes[cy:] + no[cn:]


def load_all_datasets(
    n_cal_per_dataset: int = 50,
    n_test_per_dataset: int = 100,
    max_words: int = 320,
    seed: int = 42,
    offline: bool = True,
    embed_fn=None,
    cache: Optional[SQLiteCache] = None,
    embed_model_name: str = "BAAI/bge-small-en-v1.5",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    all_cal, all_test = [], []
    for c, t in (
        load_squad_v2(n_cal_per_dataset, n_test_per_dataset, max_words=max_words, seed=seed, offline=offline, embed_fn=embed_fn, cache=cache, embed_model_name=embed_model_name),
        load_hotpotqa_multihop(n_cal_per_dataset, n_test_per_dataset, max_words=max_words, seed=seed + 100, offline=offline),
        load_hotpotqa_partial(n_cal_per_dataset, n_test_per_dataset, max_words=max_words, seed=seed + 200, offline=offline),
        load_boolq(n_cal_per_dataset, n_test_per_dataset, max_words=max_words, seed=seed + 300, offline=offline, embed_fn=embed_fn, cache=cache, embed_model_name=embed_model_name),
    ):
        all_cal.extend(c)
        all_test.extend(t)
    return all_cal, all_test


def apply_retrieval_corruption(
    examples: Sequence[Dict[str, Any]],
    drop_rate: float,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    if drop_rate <= 0.0:
        return [dict(ex) for ex in examples]
    rng = random.Random(seed)
    distractor_pool = [
        {"title": c["title"], "text": c["text"], "is_supporting": False, "is_gold": False}
        for ex in examples
        for c in ex["contexts"]
        if not c.get("is_supporting", c.get("is_gold", False))
    ]
    out: List[Dict[str, Any]] = []
    for ex in examples:
        ec = dict(ex)
        ctxs = [dict(c) for c in ex["contexts"]]
        sup_idx = [i for i, c in enumerate(ctxs) if c.get("is_supporting", c.get("is_gold", False))]
        if sup_idx:
            n_drop = len(sup_idx) if drop_rate >= 1.0 else min(len(sup_idx), int(round(len(sup_idx) * drop_rate)))
            drop_set = set(rng.sample(sup_idx, n_drop))
            seen = {c["text"] for c in ctxs}
            for di in drop_set:
                rep = None
                for _ in range(25):
                    cand = rng.choice(distractor_pool)
                    if cand["text"] not in seen:
                        rep = dict(cand)
                        break
                if rep is None:
                    rep = {"title": "distractor_pad", "text": "No relevant details are provided here.", "is_supporting": False, "is_gold": False}
                ctxs[di] = rep
                seen.add(rep["text"])
        titles = list(dict.fromkeys(c["title"] for c in ctxs if c.get("is_supporting", c.get("is_gold", False))))
        ec["contexts"] = ctxs
        ec["supporting_titles"] = titles
        ec["gold_titles"] = titles
        ec["num_supporting_present"] = len(titles)
        ec["num_gold_present"] = len(titles)
        ec["evidence_sufficient"] = len(titles) >= (2 if ex["dataset"].startswith("hotpotqa") else 1)
        if len(titles) == 0:
            ec["is_answerable"] = False
        out.append(ec)
    return out
