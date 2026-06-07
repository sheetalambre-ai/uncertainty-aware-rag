# ==========================================================
# UTILITY-AWARE DATA PIPELINE
# ==========================================================
#
# Uncertainty-Aware Utility Optimization
# for Retrieval-Augmented LLM Systems
#
# FINAL LARGE-SCALE BENCHMARK VERSION
#
# ==========================================================
#
# Key Features
# ------------
#
# - Multi-domain QA evaluation
# - Multi-hop reasoning datasets
# - Ambiguity-aware datasets
# - Dense hard negatives
# - BM25 hard negatives
# - Retrieval stress testing
# - Utility-aware metadata
# - Difficulty annotations
# - Query-type annotations
# - Long-context benchmarking
# - Large-scale evaluation
# - Cached dense retrieval embeddings
# - Scalable benchmark loading
#
# ==========================================================

# Workaround for pyarrow crash in sentence_transformers
try:
    import pyarrow
    import datasets
except ImportError:
    pass

import random
import hashlib
import numpy as np

from datasets import load_dataset

from rank_bm25 import BM25Okapi

from sklearn.metrics.pairwise import (
    cosine_similarity
)

from sentence_transformers import (
    SentenceTransformer
)

# ==========================================================
# GLOBAL CONFIG
# ==========================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)

# ==========================================================
# RETRIEVAL MODEL
# ==========================================================

from config import EMBED_MODEL

# NOTE: Embedding Geometry Mismatch
# The data pipeline currently uses "all-MiniLM-L6-v2" for hard-negative generation,
# while retriever.py uses EMBED_MODEL (e.g., BAAI/bge-small-en-v1.5).
# To avoid breaking current intermediate experiments and caches, we
# temporarily retain the MiniLM hardcoding.
# Future alignment: DENSE_MODEL = SentenceTransformer(EMBED_MODEL)

DENSE_MODEL = SentenceTransformer(
    EMBED_MODEL
)

# ==========================================================
# GLOBAL EMBEDDING CACHE
# ==========================================================

POOL_EMBEDDING_CACHE = {}

# ==========================================================
# FINAL BENCHMARK SETTINGS
# ==========================================================

MAX_CONTEXTS = 50

MAX_CONTEXT_LEN = 96

NEGATIVE_POOL_SIZE = 300

BM25_NEGATIVES = 15

DENSE_NEGATIVES = 15

TOTAL_NEGATIVES = (
    BM25_NEGATIVES
    +
    DENSE_NEGATIVES
)

# ==========================================================
# DATASET SIZES
# ==========================================================

HOTPOT_ROWS = 150
TRIVIA_ROWS = 150
NQ_ROWS = 150
WIKI2_ROWS = 150
ASQA_ROWS = 120
POPQA_ROWS = 120

DEV_PER_DATASET = 15

# ==========================================================
# CLEAN
# ==========================================================

def clean(text):

    if text is None:
        return ""

    text = str(text)

    text = text.replace("\n", " ")

    text = " ".join(
        text.split()
    )

    words = text.split()

    return " ".join(
        words[:MAX_CONTEXT_LEN]
    )

# ==========================================================
# HASH
# ==========================================================

def stable_hash(text):

    return hashlib.md5(

        text.encode("utf-8")

    ).hexdigest()[:16]

# ==========================================================
# QUERY TYPE
# ==========================================================

def detect_query_type(question):

    q = question.lower()

    if any(

        w in q

        for w in [

            "compare",
            "difference",
            "versus"
        ]
    ):

        return "comparison"

    if any(

        w in q

        for w in [

            "why",
            "how"
        ]
    ):

        return "reasoning"

    if any(

        w in q

        for w in [

            "when",
            "year",
            "date"
        ]
    ):

        return "temporal"

    if any(

        w in q

        for w in [

            "who",
            "which",
            "what"
        ]
    ):

        return "factoid"

    return "open"

# ==========================================================
# DIFFICULTY
# ==========================================================

def estimate_difficulty(
    question,
    contexts
):

    qlen = len(
        question.split()
    )

    clen = np.mean([

        len(c.split())

        for c in contexts
    ])

    score = 0

    if qlen > 12:
        score += 1

    if clen > 120:
        score += 1

    q = question.lower()

    if any(

        w in q

        for w in [

            "why",
            "how",
            "compare"
        ]
    ):

        score += 2

    if score <= 1:
        return "easy"

    elif score <= 3:
        return "medium"

    return "hard"

# ==========================================================
# BM25 HARD NEGATIVES
# ==========================================================

def bm25_hard_negatives(
    question,
    gold_context,
    pool,
    k=BM25_NEGATIVES
):

    tokenized = [

        p.lower().split()

        for p in pool
    ]

    bm25 = BM25Okapi(
        tokenized
    )

    scores = bm25.get_scores(
        question.lower().split()
    )

    ranked = np.argsort(scores)[::-1]

    negatives = []

    for idx in ranked:

        cand = pool[idx]

        if cand == gold_context:
            continue

        negatives.append(cand)

        if len(negatives) >= k:
            break

    return negatives

# ==========================================================
# DENSE HARD NEGATIVES
# ==========================================================

def dense_hard_negatives(

    question,

    gold_context,

    pool,

    k=DENSE_NEGATIVES
):

    try:

        # --------------------------------------------------
        # STABLE CACHE KEY
        # --------------------------------------------------

        pool_key = stable_hash(
            "||".join(pool[:50])
        )

        # --------------------------------------------------
        # CACHE EMBEDDINGS
        # --------------------------------------------------

        if pool_key not in POOL_EMBEDDING_CACHE:

            POOL_EMBEDDING_CACHE[
                pool_key
            ] = DENSE_MODEL.encode(

                pool,

                batch_size=64,

                show_progress_bar=False,

                convert_to_numpy=True
            )

        pool_embs = (

            POOL_EMBEDDING_CACHE[
                pool_key
            ]
        )

        # --------------------------------------------------
        # QUERY EMBEDDING
        # --------------------------------------------------

        query_emb = DENSE_MODEL.encode(

            [question],

            convert_to_numpy=True
        )

        sims = cosine_similarity(

            query_emb,

            pool_embs

        )[0]

        ranked = np.argsort(
            sims
        )[::-1]

        negatives = []

        for idx in ranked:

            cand = pool[idx]

            if cand == gold_context:
                continue

            negatives.append(cand)

            if len(negatives) >= k:
                break

        return negatives

    except:

        return []

# ==========================================================
# BUILD CONTEXTS
# ==========================================================

def build_contexts(
    question,
    gold_context,
    pool
):

    bm25_neg = bm25_hard_negatives(

        question=question,

        gold_context=gold_context,

        pool=pool
    )

    dense_neg = dense_hard_negatives(

        question=question,

        gold_context=gold_context,

        pool=pool
    )

    contexts = [

        clean(gold_context)
    ]

    contexts.extend(

        [clean(x) for x in bm25_neg]
    )

    contexts.extend(

        [clean(x) for x in dense_neg]
    )

    # ------------------------------------------------------
    # REMOVE DUPLICATES
    # ------------------------------------------------------

    unique = []

    seen = set()

    for c in contexts:

        if c not in seen:

            unique.append(c)

            seen.add(c)

    # ------------------------------------------------------
    # SHUFFLE
    # ------------------------------------------------------

    random.shuffle(unique)

    return unique[:MAX_CONTEXTS]

# ==========================================================
# BUILD ROW
# ==========================================================

def make_row(
    dataset,
    qid,
    question,
    answer,
    gold_context,
    pool
):

    contexts = build_contexts(

        question=question,

        gold_context=gold_context,

        pool=pool
    )

    gold_positions = []

    for i, c in enumerate(contexts):

        if clean(gold_context) == c:

            gold_positions.append(i)

    return {

        "dataset":
            dataset,

        "id":
            f"{dataset}_{qid}",

        "hash_id":
            stable_hash(question),

        "question":
            clean(question),

        "answer":
            clean(answer),

        "contexts":
            contexts,

        "gold_positions":
            gold_positions,

        "difficulty":

            estimate_difficulty(
                question,
                contexts
            ),

        "query_type":

            detect_query_type(
                question
            )
    }

# ==========================================================
# HOTPOTQA
# ==========================================================

def load_hotpotqa(limit=HOTPOT_ROWS):

    print(
        "Loading HotpotQA..."
    )

    ds = load_dataset(

        "hotpot_qa",

        "distractor",

        split=f"validation[:{limit}]"
    )

    rows = []
    pool = []

    for x in ds:

        try:

            sents = []

            for grp in x["context"]["sentences"]:
                sents.extend(grp)

            txt = clean(
                " ".join(sents[:25])
            )

            pool.append(txt)

        except:
            continue

    pool = pool[:NEGATIVE_POOL_SIZE]

    for i, x in enumerate(ds):

        try:

            sents = []

            for grp in x["context"]["sentences"]:
                sents.extend(grp)

            gold = clean(
                " ".join(sents[:25])
            )

            rows.append(

                make_row(

                    dataset="hotpotqa",

                    qid=i,

                    question=x["question"],

                    answer=x["answer"],

                    gold_context=gold,

                    pool=pool
                )
            )

        except:
            continue

    return rows

# ==========================================================
# TRIVIAQA
# ==========================================================

def load_triviaqa(limit=TRIVIA_ROWS):

    print(
        "Loading TriviaQA..."
    )

    ds = load_dataset(

        "trivia_qa",

        "rc",

        split=f"validation[:{limit}]"
    )

    rows = []
    pool = []

    for x in ds:

        try:

            ctx = clean(

                x["entity_pages"][
                    "wiki_context"
                ][0]
            )

            pool.append(ctx)

        except:
            continue

    pool = pool[:NEGATIVE_POOL_SIZE]

    for i, x in enumerate(ds):

        try:

            gold = clean(

                x["entity_pages"][
                    "wiki_context"
                ][0]
            )

            rows.append(

                make_row(

                    dataset="triviaqa",

                    qid=i,

                    question=x["question"],

                    answer=x["answer"]["value"],

                    gold_context=gold,

                    pool=pool
                )
            )

        except:
            continue

    return rows

# ==========================================================
# NATURAL QUESTIONS
# ==========================================================

def load_nq(limit=NQ_ROWS):

    print(
        "Loading Natural Questions..."
    )

    ds = load_dataset(

        "natural_questions",

        split=f"validation[:{limit}]"
    )

    rows = []
    pool = []

    for x in ds:

        try:

            txt = clean(

                " ".join(

                    x["document"][
                        "tokens"
                    ]["token"][:200]
                )
            )

            pool.append(txt)

        except:
            continue

    pool = pool[:NEGATIVE_POOL_SIZE]

    for i, x in enumerate(ds):

        try:

            gold = clean(

                " ".join(

                    x["document"][
                        "tokens"
                    ]["token"][:200]
                )
            )

            anns = x[
                "annotations"
            ]["short_answers"]

            if not anns:
                continue

            texts = anns[0]["text"]

            if not texts:
                continue

            answer = clean(
                texts[0]
            )

            rows.append(

                make_row(

                    dataset="nq",

                    qid=i,

                    question=x["question"]["text"],

                    answer=answer,

                    gold_context=gold,

                    pool=pool
                )
            )

        except:
            continue

    return rows

# ==========================================================
# 2WIKIMULTIHOPQA
# ==========================================================

def load_2wiki(limit=WIKI2_ROWS):

    print(
        "Loading 2WikiMultihopQA..."
    )

    try:

        ds = load_dataset(

            "scholarly-shadows-syndicate/2wikimultihopqa",

            split=f"train[:{limit}]"
        )

    except:

        print(
            "2Wiki unavailable."
        )

        return []

    rows = []
    pool = []

    for x in ds:

        try:

            ctx = clean(
                " ".join(x["context"])
            )

            pool.append(ctx)

        except:
            continue

    pool = pool[:NEGATIVE_POOL_SIZE]

    for i, x in enumerate(ds):

        try:

            gold = clean(
                " ".join(x["context"])
            )

            rows.append(

                make_row(

                    dataset="2wiki",

                    qid=i,

                    question=x["question"],

                    answer=x["answer"],

                    gold_context=gold,

                    pool=pool
                )
            )

        except:
            continue

    return rows

# ==========================================================
# ASQA
# ==========================================================

def load_asqa(limit=ASQA_ROWS):

    print(
        "Loading ASQA..."
    )

    try:

        ds = load_dataset(

            "din0s/asqa",

            split=f"train[:{limit}]"
        )

    except:

        print(
            "ASQA unavailable."
        )

        return []

    rows = []
    pool = []

    for x in ds:

        try:

            ctx = clean(
                x["wikipages"][0]
            )

            pool.append(ctx)

        except:
            continue

    pool = pool[:NEGATIVE_POOL_SIZE]

    for i, x in enumerate(ds):

        try:

            gold = clean(
                x["wikipages"][0]
            )

            answer = clean(
                x["annotations"][0]["long_answer"]
            )

            rows.append(

                make_row(

                    dataset="asqa",

                    qid=i,

                    question=x["ambiguous_question"],

                    answer=answer,

                    gold_context=gold,

                    pool=pool
                )
            )

        except:
            continue

    return rows

# ==========================================================
# POPQA
# ==========================================================

def load_popqa(limit=POPQA_ROWS):

    print(
        "Loading PopQA..."
    )

    try:

        ds = load_dataset(

            "akariasai/PopQA",

            split=f"test[:{limit}]"
        )

    except:

        print(
            "PopQA unavailable."
        )

        return []

    rows = []
    pool = []

    for x in ds:

        try:

            txt = clean(
                x["context"]
            )

            pool.append(txt)

        except:
            continue

    pool = pool[:NEGATIVE_POOL_SIZE]

    for i, x in enumerate(ds):

        try:

            gold = clean(
                x["context"]
            )

            rows.append(

                make_row(

                    dataset="popqa",

                    qid=i,

                    question=x["question"],

                    answer=x["possible_answers"][0],

                    gold_context=gold,

                    pool=pool
                )
            )

        except:
            continue

    return rows

# ==========================================================
# LOAD ALL
# ==========================================================

def load_all(
    seed=SEED,
    shuffle=True
):

    random.seed(seed)

    rows = []

    rows.extend(
        load_hotpotqa()
    )

    rows.extend(
        load_triviaqa()
    )

    rows.extend(
        load_nq()
    )

    rows.extend(
        load_2wiki()
    )

    rows.extend(
        load_asqa()
    )

    rows.extend(
        load_popqa()
    )

    if shuffle:
        random.shuffle(rows)

    dev = []
    test = []

    seen = {}

    for row in rows:

        ds = row["dataset"]

        seen.setdefault(ds, 0)

        if seen[ds] < DEV_PER_DATASET:

            dev.append(row)

            seen[ds] += 1

        else:

            test.append(row)

    return {

        "dev":
            dev,

        "test":
            test
    }

# ==========================================================
# DEBUG
# ==========================================================

if __name__ == "__main__":

    print(
        "\n========== "
        "DATA PIPELINE "
        "==========\n"
    )

    data = load_all()

    print(
        "DEV SIZE:",
        len(data["dev"])
    )

    print(
        "TEST SIZE:",
        len(data["test"])
    )

    sample = data["test"][0]

    print(
        "\nQuestion:",
        sample["question"]
    )

    print(
        "Answer:",
        sample["answer"]
    )

    print(
        "Difficulty:",
        sample["difficulty"]
    )

    print(
        "Query Type:",
        sample["query_type"]
    )

    print(
        "Contexts:",
        len(sample["contexts"])
    )

    print(
        "Gold Positions:",
        sample["gold_positions"]
    )