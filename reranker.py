# ==========================================================
# CROSS-ENCODER RERANKER
# ==========================================================
#
# Features:
# - Cross-encoder reranking
# - Shared reranking pool
# - Publication-grade retrieval refinement
# - Fair selector benchmarking
#
# ==========================================================

# Workaround for pyarrow crash in sentence_transformers
try:
    import pyarrow
    import datasets
except ImportError:
    pass

import numpy as np

from sentence_transformers import (
    CrossEncoder
)

# ==========================================================
# MODEL
# ==========================================================

RERANK_MODEL = (
    "cross-encoder/"
    "ms-marco-MiniLM-L-6-v2"
)

_reranker = None

# ==========================================================
# LOAD MODEL
# ==========================================================

def get_reranker():

    global _reranker

    if _reranker is None:

        _reranker = CrossEncoder(
            RERANK_MODEL
        )

    return _reranker

# ==========================================================
# TOKEN LENGTH
# ==========================================================

def toklen(text):

    return len(
        str(text).split()
    )

# ==========================================================
# CROSS-ENCODER RERANK
# ==========================================================

def rerank(
    query,
    docs,
    topk=20
):

    if not docs:
        return []

    model = get_reranker()

    pairs = [

        (query, d)

        for d in docs
    ]

    scores = model.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False
    )

    order = np.argsort(scores)[::-1]

    reranked = [

        docs[i]

        for i in order[:topk]
    ]

    rerank_scores = [

        float(scores[i])

        for i in order[:topk]
    ]

    return {

        "docs": reranked,
        "scores": rerank_scores
    }

# ==========================================================
# TOKEN-AWARE RERANK
# ==========================================================

def rerank_token_aware(
    query,
    docs,
    budget
):

    if not docs:
        return []

    out = rerank(
        query=query,
        docs=docs,
        topk=len(docs)
    )

    ranked_docs = out["docs"]
    scores = out["scores"]

    scored = []

    for d, s in zip(
        ranked_docs,
        scores
    ):

        density = (
            s
            /
            max(
                toklen(d),
                1
            )
        )

        scored.append(
            (density, d)
        )

    scored.sort(
        reverse=True
    )

    selected = []
    used = 0

    for _, d in scored:

        t = toklen(d)

        if used + t > budget:
            continue

        selected.append(d)

        used += t

    return selected

# ==========================================================
# RERANK + TRUNCATE
# ==========================================================

def rerank_truncate(
    query,
    docs,
    budget
):

    out = rerank(
        query=query,
        docs=docs,
        topk=len(docs)
    )

    ranked = out["docs"]

    selected = []
    used = 0

    for d in ranked:

        t = toklen(d)

        if used + t > budget:
            break

        selected.append(d)

        used += t

    return selected

# ==========================================================
# RERANK DIAGNOSTICS
# ==========================================================

def rerank_hit(
    reranked_docs,
    answer
):

    ans = str(answer).lower()

    for d in reranked_docs:

        if ans in d.lower():
            return 1

    return 0

# ==========================================================
# SCORE ANALYSIS
# ==========================================================

def score_distribution(
    scores
):

    if not scores:

        return {

            "mean": 0.0,
            "std": 0.0,
            "max": 0.0,
            "min": 0.0
        }

    arr = np.array(scores)

    return {

        "mean":
            float(arr.mean()),

        "std":
            float(arr.std()),

        "max":
            float(arr.max()),

        "min":
            float(arr.min())
    }

# ==========================================================
# DEBUG
# ==========================================================

if __name__ == "__main__":

    docs = [

        "Von Miller had five solo tackles.",

        "The Broncos won Super Bowl 50.",

        "Python is a programming language.",

        "Von Miller recorded 2.5 sacks.",

        "Deep learning uses neural networks."
    ]

    query = (
        "How many solo tackles "
        "did Von Miller have?"
    )

    print(
        "\n========== "
        "RERANKER DEBUG "
        "==========\n"
    )

    out = rerank(
        query=query,
        docs=docs,
        topk=5
    )

    for i, (
        d,
        s
    ) in enumerate(

        zip(
            out["docs"],
            out["scores"]
        )
    ):

        print(
            f"[{i}] "
            f"{round(s,4)} "
            f"{d}"
        )

    print(
        "\nToken-Aware Selection:\n"
    )

    sel = rerank_token_aware(
        query=query,
        docs=docs,
        budget=40
    )

    for i, d in enumerate(sel):

        print(f"[{i}] {d}")