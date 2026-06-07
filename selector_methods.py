# ==========================================================
# SELECTOR METHODS
# ==========================================================
#
# FINAL CHUNK-ALIGNED VERSION
#
# Features:
# - Canonical token accounting
# - Strict budget enforcement
# - Chunk-aware retrieval alignment
# - Diversity-aware retrieval
# - Coverage-aware optimization
# - Utility-density selection
# - Adaptive overflow control
# - Scientifically valid budgeting
# - No invalid fallback injection
#
# ==========================================================

import math
import re

import numpy as np

from sklearn.metrics.pairwise import (
    cosine_similarity
)

from retriever import (
    embed_texts
)

from embedding_cache import (
    batch_cached_embeddings
)

# ==========================================================
# TOKEN UTILS
# ==========================================================

from token_util import (
    token_length,
    document_tokens
)

# ==========================================================
# TOKEN COST
# ==========================================================

def token_cost(text):

    return int(
        document_tokens(text)
    )

# ==========================================================
# BUDGET CHECK
# ==========================================================

def can_add_document(

    used_tokens,

    doc_tokens,

    budget,

    overflow_ratio=1.10,

    allow_overflow=False
):

    projected = (
        used_tokens + doc_tokens
    )

    # ------------------------------------------------------
    # STRICT BUDGET
    # ------------------------------------------------------

    if not allow_overflow:

        return projected <= budget

    # ------------------------------------------------------
    # SOFT OVERFLOW
    # ------------------------------------------------------

    if projected <= budget:
        return True

    overflow = (

        projected

        /

        max(budget, 1)
    )

    return overflow <= overflow_ratio

# ==========================================================
# FILTER VALID DOCS
# ==========================================================

def filter_budget_valid_docs(

    candidate_docs,

    budget
):

    valid = []

    for d in candidate_docs:

        if token_cost(d) <= budget:

            valid.append(d)

    return valid

# ==========================================================
# METADATA
# ==========================================================

def build_metadata(

    selected_docs,

    candidate_docs,

    budget,

    used_tokens
):

    utilization = (

        used_tokens

        /

        max(budget, 1)
    )

    candidate_tokens = int(

        sum(
            token_cost(x)
            for x in candidate_docs
        )
    )

    compression_ratio = (

        candidate_tokens

        /

        max(used_tokens, 1)
    )

    return {

        "budget":
            int(budget),

        "used_tokens":
            int(used_tokens),

        "token_utilization":
            float(utilization),

        "compression_ratio":
            float(compression_ratio),

        "selection_ratio":
            float(
                len(selected_docs)
                /
                max(len(candidate_docs),1)
            )
    }

# ==========================================================
# FORMAT OUTPUT
# ==========================================================

def format_output(

    selected_docs,

    candidate_docs,

    budget,

    used_tokens
):

    metadata = build_metadata(

        selected_docs=
            selected_docs,

        candidate_docs=
            candidate_docs,

        budget=
            budget,

        used_tokens=
            used_tokens
    )

    return {

        "selected_docs":
            selected_docs,

        "metadata":
            metadata
    }

# ==========================================================
# RECOVER TOKENS
# ==========================================================

def recover_used_tokens(

    selected_docs
):

    return int(

        sum(

            token_cost(x)

            for x in selected_docs
        )
    )

# ==========================================================
# SENTENCE SPLIT
# ==========================================================

def split_sentences(text):

    sents = re.split(

        r'(?<=[.!?]) +',

        str(text)
    )

    out = []

    for s in sents:

        s = s.strip()

        if len(s) == 0:
            continue

        if token_length(s) < 5:
            continue

        out.append(s)

    return out

# ==========================================================
# SORT BY SCORES
# ==========================================================

def sort_by_scores(

    candidate_docs,

    retrieval_scores=None
):

    if retrieval_scores is None:

        return candidate_docs

    order = np.argsort(
        retrieval_scores
    )[::-1]

    ranked_docs = [

        candidate_docs[i]

        for i in order
    ]

    return ranked_docs

# ==========================================================
# TOP-K
# ==========================================================

def topk_selector(

    query,

    candidate_docs,

    budget,

    retrieval_scores=None
):

    if retrieval_scores is not None:
        zipped = list(zip(candidate_docs, retrieval_scores))
        zipped.sort(key=lambda x: x[1], reverse=True)
        ranked_docs = [doc for doc, score in zipped]
    else:
        ranked_docs = candidate_docs

    ranked_docs = filter_budget_valid_docs(
        ranked_docs,
        budget
    )

    out = []

    used = 0

    for d in ranked_docs:

        t = token_cost(d)

        if not can_add_document(

            used_tokens=used,

            doc_tokens=t,

            budget=budget
        ):
            continue

        out.append(d)

        used += t

    used = recover_used_tokens(out)

    return format_output(

        selected_docs=out,

        candidate_docs=candidate_docs,

        budget=budget,

        used_tokens=used
    )

# ==========================================================
# GREEDY
# ==========================================================

def greedy_selector(

    query,

    candidate_docs,

    budget,

    allow_overflow=False
):

    candidate_docs = filter_budget_valid_docs(

        candidate_docs,
        budget
    )

    if not candidate_docs:

        return format_output(
            [],
            [],
            budget,
            0
        )

    q_emb = embed_texts(
        [query]
    )[0]

    d_embs = batch_cached_embeddings(

        candidate_docs,

        embed_texts
    )

    sims = cosine_similarity(

        [q_emb],

        d_embs

    )[0]

    order = np.argsort(
        sims
    )[::-1]

    out = []

    used = 0

    for idx in order:

        d = candidate_docs[idx]

        t = token_cost(d)

        if not can_add_document(

            used_tokens=used,

            doc_tokens=t,

            budget=budget,

            allow_overflow=allow_overflow
        ):
            continue

        out.append(d)

        used += t

    used = recover_used_tokens(out)

    return format_output(

        selected_docs=out,

        candidate_docs=candidate_docs,

        budget=budget,

        used_tokens=used
    )

# ==========================================================
# MMR
# ==========================================================

def mmr_selector(

    query,

    candidate_docs,

    budget,

    lam=0.7
):

    candidate_docs = filter_budget_valid_docs(

        candidate_docs,
        budget
    )

    if not candidate_docs:

        return format_output(
            [],
            [],
            budget,
            0
        )

    q_emb = embed_texts(
        [query]
    )[0]

    d_embs = batch_cached_embeddings(

        candidate_docs,

        embed_texts
    )

    rel = cosine_similarity(

        [q_emb],

        d_embs

    )[0]

    selected = []

    selected_idx = []

    remaining = list(
        range(len(candidate_docs))
    )

    used = 0

    while remaining:

        best = None

        best_score = -1e9

        for idx in remaining:

            doc = candidate_docs[idx]

            t = token_cost(doc)

            if not can_add_document(

                used_tokens=used,

                doc_tokens=t,

                budget=budget
            ):
                continue

            redundancy = 0.0

            if selected_idx:

                redundancy = max(

                    cosine_similarity(

                        [d_embs[idx]],

                        d_embs[selected_idx]

                    )[0]
                )

            score = (

                lam * rel[idx]

                -

                (1-lam) * redundancy
            )

            density = (
                score
                /
                math.sqrt(t + 1)
            )

            if density > best_score:

                best_score = density

                best = idx

        if best is None:
            break

        selected.append(
            candidate_docs[best]
        )

        selected_idx.append(best)

        used += token_cost(
            candidate_docs[best]
        )

        remaining.remove(best)

    used = recover_used_tokens(selected)

    return format_output(

        selected_docs=selected,

        candidate_docs=candidate_docs,

        budget=budget,

        used_tokens=used
    )

# ==========================================================
# FACILITY LOCATION
# ==========================================================

def facility_location_selector(

    query,

    candidate_docs,

    budget
):

    candidate_docs = filter_budget_valid_docs(

        candidate_docs,
        budget
    )

    if not candidate_docs:

        return format_output(
            [],
            [],
            budget,
            0
        )

    q_emb = embed_texts(
        [query]
    )[0]

    d_embs = batch_cached_embeddings(

        candidate_docs,

        embed_texts
    )

    rel = cosine_similarity(

        [q_emb],

        d_embs

    )[0]

    sim_matrix = cosine_similarity(

        d_embs,

        d_embs
    )

    selected = []

    remaining = list(
        range(len(candidate_docs))
    )

    used = 0

    current_max = np.zeros(
        len(candidate_docs)
    )

    while remaining:

        best = None

        best_gain = -1e9

        for idx in remaining:

            doc = candidate_docs[idx]

            t = token_cost(doc)

            if not can_add_document(

                used_tokens=used,

                doc_tokens=t,

                budget=budget
            ):
                continue

            proposed = np.maximum(

                current_max,

                sim_matrix[:, idx]
            )

            coverage_gain = (

                proposed.sum()

                -

                current_max.sum()
            )

            gain = (

                0.7 * rel[idx]

                +

                0.3 * coverage_gain
            )

            density = gain / math.sqrt(t + 1)

            if density > best_gain:

                best_gain = density

                best = idx

        if best is None:
            break

        selected.append(
            candidate_docs[best]
        )

        used += token_cost(
            candidate_docs[best]
        )

        current_max = np.maximum(

            current_max,

            sim_matrix[:, best]
        )

        remaining.remove(best)

    used = recover_used_tokens(selected)

    return format_output(

        selected_docs=selected,

        candidate_docs=candidate_docs,

        budget=budget,

        used_tokens=used
    )

# ==========================================================
# XQUAD
# ==========================================================

def xquad_selector(

    query,

    candidate_docs,

    budget,

    lam=0.6
):

    candidate_docs = filter_budget_valid_docs(

        candidate_docs,
        budget
    )

    if not candidate_docs:

        return format_output(
            [],
            [],
            budget,
            0
        )

    q_emb = embed_texts(
        [query]
    )[0]

    d_embs = batch_cached_embeddings(

        candidate_docs,

        embed_texts
    )

    rel = cosine_similarity(

        [q_emb],

        d_embs

    )[0]

    selected = []

    selected_idx = []

    remaining = list(
        range(len(candidate_docs))
    )

    used = 0

    while remaining:

        best = None

        best_score = -1e9

        for idx in remaining:

            doc = candidate_docs[idx]

            t = token_cost(doc)

            if not can_add_document(

                used_tokens=used,

                doc_tokens=t,

                budget=budget
            ):
                continue

            diversity = 1.0

            if selected_idx:

                sims = cosine_similarity(

                    [d_embs[idx]],

                    d_embs[selected_idx]

                )[0]

                diversity = 1 - max(sims)

            score = (

                lam * rel[idx]

                +

                (1-lam) * diversity
            )

            density = (
                score
                /
                math.sqrt(t + 1)
            )

            if density > best_score:

                best_score = density

                best = idx

        if best is None:
            break

        selected.append(
            candidate_docs[best]
        )

        selected_idx.append(best)

        used += token_cost(
            candidate_docs[best]
        )

        remaining.remove(best)

    used = recover_used_tokens(selected)

    return format_output(

        selected_docs=selected,

        candidate_docs=candidate_docs,

        budget=budget,

        used_tokens=used
    )

# ==========================================================
# COVERAGE
# ==========================================================

def coverage_selector(

    query,

    candidate_docs,

    budget
):

    candidate_docs = filter_budget_valid_docs(

        candidate_docs,
        budget
    )

    if not candidate_docs:

        return format_output(
            [],
            [],
            budget,
            0
        )

    q_emb = embed_texts(
        [query]
    )[0]

    d_embs = batch_cached_embeddings(

        candidate_docs,

        embed_texts
    )

    rel = cosine_similarity(

        [q_emb],

        d_embs

    )[0]

    sim_matrix = cosine_similarity(

        d_embs,

        d_embs
    )

    selected = []

    remaining = list(
        range(len(candidate_docs))
    )

    used = 0

    coverage = np.zeros(
        len(candidate_docs)
    )

    while remaining:

        best = None

        best_score = -1e9

        for idx in remaining:

            doc = candidate_docs[idx]

            t = token_cost(doc)

            if not can_add_document(

                used_tokens=used,

                doc_tokens=t,

                budget=budget
            ):
                continue

            new_cov = np.maximum(

                coverage,

                sim_matrix[:, idx]
            )

            cov_gain = (

                new_cov.sum()

                -

                coverage.sum()
            )

            score = (

                rel[idx]

                +

                cov_gain
            ) / math.sqrt(
                t + 1
            )

            if score > best_score:

                best_score = score

                best = idx

        if best is None:
            break

        selected.append(
            candidate_docs[best]
        )

        used += token_cost(
            candidate_docs[best]
        )

        coverage = np.maximum(

            coverage,

            sim_matrix[:, best]
        )

        remaining.remove(best)

    used = recover_used_tokens(selected)

    return format_output(

        selected_docs=selected,

        candidate_docs=candidate_docs,

        budget=budget,

        used_tokens=used
    )

# ==========================================================
# SELECTIVE CONTEXT
# ==========================================================

def selective_context_selector(

    query,

    candidate_docs,

    budget
):

    q_emb = embed_texts(
        [query]
    )[0]

    all_sentences = []

    for doc in candidate_docs:

        sents = split_sentences(doc)

        all_sentences.extend(sents)

    if not all_sentences:

        return format_output(
            [],
            candidate_docs,
            budget,
            0
        )

    sent_embs = batch_cached_embeddings(

        all_sentences,

        embed_texts
    )

    sims = cosine_similarity(

        [q_emb],

        sent_embs

    )[0]

    ranked = sorted(

        zip(sims, all_sentences),

        reverse=True
    )

    out = []

    used = 0

    for sim, sent in ranked:

        t = token_cost(sent)

        if not can_add_document(

            used_tokens=used,

            doc_tokens=t,

            budget=budget
        ):
            continue

        out.append(sent)

        used += t

    used = recover_used_tokens(out)

    return format_output(

        selected_docs=out,

        candidate_docs=candidate_docs,

        budget=budget,

        used_tokens=used
    )

# ==========================================================
# LLMLINGUA
# ==========================================================

def llmlingua_selector(

    query,

    candidate_docs,

    budget,

    keep_ratio=0.4
):

    q_emb = embed_texts(
        [query]
    )[0]

    compressed = []

    for doc in candidate_docs:

        sents = split_sentences(doc)

        if not sents:
            continue

        sent_embs = batch_cached_embeddings(

            sents,

            embed_texts
        )

        sims = cosine_similarity(

            [q_emb],

            sent_embs

        )[0]

        ranked = sorted(

            zip(sims, sents),

            reverse=True
        )

        keep = max(

            1,

            int(len(ranked) * keep_ratio)
        )

        kept = [

            s for _, s

            in ranked[:keep]
        ]

        kept = list(
            dict.fromkeys(kept)
        )

        compressed.append(
            " ".join(kept)
        )

    return greedy_selector(

        query=query,

        candidate_docs=compressed,

        budget=budget,

        allow_overflow=True
    )

# ==========================================================
# LONGLLMLINGUA
# ==========================================================

def longllmlingua_selector(

    query,

    candidate_docs,

    budget
):

    candidate_docs = filter_budget_valid_docs(

        candidate_docs,
        int(budget * 1.10)
    )

    if not candidate_docs:

        return format_output(
            [],
            [],
            budget,
            0
        )

    q_emb = embed_texts(
        [query]
    )[0]

    d_embs = batch_cached_embeddings(

        candidate_docs,

        embed_texts
    )

    sims = cosine_similarity(

        [q_emb],

        d_embs

    )[0]

    scored = []

    for sim, doc in zip(

        sims,

        candidate_docs
    ):

        density = (

            sim

            /

            math.sqrt(
                max(token_cost(doc),1)
            )
        )

        scored.append(
            (density, doc)
        )

    scored.sort(
        reverse=True
    )

    out = []

    used = 0

    for density, doc in scored:

        t = token_cost(doc)

        if not can_add_document(

            used_tokens=used,

            doc_tokens=t,

            budget=budget,

            allow_overflow=True
        ):
            continue

        out.append(doc)

        used += t

    used = recover_used_tokens(out)

    return format_output(

        selected_docs=out,

        candidate_docs=candidate_docs,

        budget=budget,

        used_tokens=used
    )

# ==========================================================
# DETR
# ==========================================================

def detr_selector(

    query,

    candidate_docs,

    budget,

    retrieval_scores=None,

    entropy_threshold=0.35,

    min_k=5,

    max_k=50
):

    if retrieval_scores is not None:
        zipped = list(zip(candidate_docs, retrieval_scores))
        zipped.sort(key=lambda x: x[1], reverse=True)
        zipped = [item for item in zipped if token_cost(item[0]) <= budget]
        if not zipped:
            return format_output([], [], budget, 0)
        ranked_docs = [doc for doc, score in zipped]
        sorted_scores = [score for doc, score in zipped]
    else:
        candidate_docs = filter_budget_valid_docs(candidate_docs, budget)
        if not candidate_docs:
            return format_output([], [], budget, 0)
        ranked_docs = candidate_docs
        sorted_scores = [1.0] * len(ranked_docs)

    from uaba import compute_entropy, retrieval_distribution

    out = []
    used = 0
    selected_scores = []

    for idx, d in enumerate(ranked_docs):
        t = token_cost(d)

        if not can_add_document(used, t, budget):
            continue

        out.append(d)
        selected_scores.append(sorted_scores[idx])
        used += t

        if len(out) >= min_k:
            probs = retrieval_distribution(selected_scores)
            H = compute_entropy(probs, raw_scores=selected_scores)

            if H < entropy_threshold:
                break

        if len(out) >= max_k:
            break

    used = recover_used_tokens(out)

    return format_output(
        selected_docs=out,
        candidate_docs=candidate_docs,
        budget=budget,
        used_tokens=used
    )

# ==========================================================
# CAR
# ==========================================================

def car_selector(

    query,

    candidate_docs,

    budget,

    retrieval_scores=None,

    alpha=1.0,

    min_budget_factor=0.8,

    max_budget_factor=2.5
):

    if retrieval_scores is None or len(retrieval_scores) == 0:
        candidate_docs = filter_budget_valid_docs(
            candidate_docs,
            int(budget * max_budget_factor)
        )
        if not candidate_docs:
            return format_output([], [], budget, 0)
        ranked_docs = candidate_docs
        out = ranked_docs[:1]
        return format_output(out, candidate_docs, budget, recover_used_tokens(out))

    mean = float(np.mean(retrieval_scores))
    std = float(np.std(retrieval_scores))
    max_score = float(np.max(retrieval_scores))

    z_score = (max_score - mean) / (std + 1e-6)
    confidence = 1.0 / (1.0 + math.exp(-z_score))

    adaptive_budget = int(budget * (1.0 + alpha * (1.0 - confidence)))
    adaptive_budget = max(int(budget * min_budget_factor), min(adaptive_budget, int(budget * max_budget_factor)))

    # Zip, sort, and filter together
    zipped = list(zip(candidate_docs, retrieval_scores))
    zipped.sort(key=lambda x: x[1], reverse=True)
    max_budget_limit = int(budget * max_budget_factor)
    zipped = [item for item in zipped if token_cost(item[0]) <= max_budget_limit]
    if not zipped:
        return format_output([], [], budget, 0)
    ranked_docs = [doc for doc, score in zipped]

    out = []
    used = 0

    for d in ranked_docs:
        t = token_cost(d)
        if not can_add_document(used, t, adaptive_budget):
            continue
        out.append(d)
        used += t

    used = recover_used_tokens(out)

    return format_output(
        selected_docs=out,
        candidate_docs=candidate_docs,
        budget=budget,
        used_tokens=used
    )

# ==========================================================
# METHOD REGISTRY
# ==========================================================

SELECTOR_REGISTRY = {

    "TopK":
        topk_selector,

    "Greedy":
        greedy_selector,

    "MMR":
        mmr_selector,

    "FacilityLocation":
        facility_location_selector,

    "xQuAD":
        xquad_selector,

    "Coverage":
        coverage_selector,

    "SelectiveContext":
        selective_context_selector,

    "LLMLingua":
        llmlingua_selector,

    "LongLLMLingua":
        longllmlingua_selector,
        
    "DETR":
        detr_selector,
        
    "CAR":
        car_selector
}