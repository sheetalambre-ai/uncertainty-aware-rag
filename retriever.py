# ==========================================================
# STOCHASTIC RETRIEVER
# ==========================================================
#
# FINAL CHUNK-AWARE VERSION
#
# Features
# --------
# - Hybrid sparse+dense retrieval
# - Chunk-aware retrieval
# - Budget-compatible retrieval units
# - Temperature-based stochastic retrieval
# - Probabilistic evidence exploration
# - Multi-seed variability
# - Entropy-aware uncertainty estimation
# - Semantic coverage estimation
# - Utility-aware candidate generation
# - Selector-compatible retrieval
# - Scientifically valid budgeting
#
# ==========================================================

# Workaround for pyarrow crash in sentence_transformers
try:
    import pyarrow
    import datasets
except ImportError:
    pass

import numpy as np
import torch

from rank_bm25 import BM25Okapi

from sentence_transformers import (
    SentenceTransformer
)

from sklearn.metrics.pairwise import (
    cosine_similarity
)

from embedding_cache import (
    batch_cached_embeddings
)

# ==========================================================
# TOKEN UTILS
# ==========================================================

from token_util import (
    token_length
)

# ==========================================================
# CONFIG
# ==========================================================

from config import (
    HYBRID_ALPHA,
    UABA_TAU,
    FINAL_TOPK,
    CHUNK_SIZE,
    CHUNK_STRIDE,
    MIN_CHUNK_SIZE
)

EMBED_MODEL_NAME = (
    "BAAI/bge-small-en-v1.5"
)

# ----------------------------------------------------------
# RETRIEVAL SAMPLING
# ----------------------------------------------------------

OVERSAMPLE_K = 40

DETERMINISTIC_RETRIEVAL = False
SUPPRESSION_FACTOR = 1.0

# ==========================================================
# MODEL
# ==========================================================

_embedder = None

def get_embedder():

    global _embedder

    if _embedder is None:

        device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        print(
            f"[Retriever] Device: {device}"
        )

        _embedder = SentenceTransformer(

            EMBED_MODEL_NAME,

            device=device
        )

    return _embedder

# ==========================================================
# EMBEDDINGS
# ==========================================================

def embed_texts(texts):

    model = get_embedder()

    emb = model.encode(

        texts,

        normalize_embeddings=True,

        batch_size=32,

        show_progress_bar=False
    )

    return np.array(
        emb,
        dtype=np.float32
    )

# ==========================================================
# TOKEN LENGTH
# ==========================================================

def toklen(text):

    return token_length(text)

# ==========================================================
# TEXT CHUNKING
# ==========================================================

def chunk_text(
    text,
    chunk_size=CHUNK_SIZE,
    stride=CHUNK_STRIDE
):
    """
    Semantic Boundary Chunking:
    Preserves exact discourse boundaries (sentences) and groups them
    using overlap-aware segmentation to maintain multi-hop coherence.
    """
    text = str(text).strip()
    if not text:
        return []
        
    import re
    # Semantic boundary detection via punctuation-aware regex
    sents = re.split(r'(?<=[.!?])\s+', text)
    sents = [s.strip() for s in sents if s.strip()]
    
    if not sents:
        sents = [text]
        
    chunks = []
    current_chunk = []
    current_tokens = 0
    
    for sent in sents:
        sent_tokens = token_length(sent)
        
        # If adding this sentence exceeds chunk_size, flush the chunk
        if current_tokens + sent_tokens > chunk_size and current_chunk:
            chunks.append(" ".join(current_chunk))
            
            # Adaptive semantic overlap (stride)
            overlap_chunk = []
            overlap_tokens = 0
            for prev_sent in reversed(current_chunk):
                pt = token_length(prev_sent)
                if overlap_tokens + pt <= stride:
                    overlap_chunk.insert(0, prev_sent)
                    overlap_tokens += pt
                else:
                    break
                    
            current_chunk = overlap_chunk
            current_tokens = overlap_tokens
            
        current_chunk.append(sent)
        current_tokens += sent_tokens
        
    if current_chunk:
        chunks.append(" ".join(current_chunk))
        
    return chunks

# ==========================================================
# CHUNK DOCUMENTS
# ==========================================================

def chunk_documents(docs):

    all_chunks = []

    for doc in docs:

        chunks = chunk_text(doc)

        all_chunks.extend(chunks)

    # ------------------------------------------------------
    # DEDUPLICATE
    # ------------------------------------------------------

    dedup = []

    seen = set()

    for chunk in all_chunks:

        key = chunk.strip()

        if key in seen:
            continue

        seen.add(key)

        dedup.append(chunk)

    return dedup

# ==========================================================
# SEMANTIC COHERENCE FILTER
# ==========================================================

def semantic_coherence_filter(
    chunks,
    query,
    embed_fn,
    threshold=0.25
):
    """
    Filter chunks by cosine similarity to the query.
    Returns chunks with similarity >= threshold.
    If all are below threshold, returns the single best chunk.
    Returns [] immediately for empty input.
    """
    if not chunks:
        return []

    query_emb = embed_fn([query])[0]

    chunk_embs = batch_cached_embeddings(
        chunks,
        embed_fn
    )

    sims = cosine_similarity(
        [query_emb],
        chunk_embs
    )[0]

    above = [
        chunks[i]
        for i, s in enumerate(sims)
        if s >= threshold
    ]

    if above:
        return above

    # All below threshold — return the TOP-4 highest-similarity chunks
    top_idx = np.argsort(sims)[::-1][:4]
    return [chunks[i] for i in top_idx]

# ==========================================================
# BM25
# ==========================================================

def bm25_retrieve(
    query,
    docs
):

    tokenized = [

        d.lower().split()

        for d in docs
    ]

    bm25 = BM25Okapi(
        tokenized
    )

    scores = bm25.get_scores(

        query.lower().split()
    )

    return np.array(
        scores,
        dtype=np.float32
    )

# ==========================================================
# DENSE RETRIEVAL
# ==========================================================

def dense_retrieve(
    query,
    docs
):

    q_emb = embed_texts(
        [query]
    )[0]

    d_embs = batch_cached_embeddings(

        docs,

        embed_texts
    )

    sims = cosine_similarity(

        [q_emb],

        d_embs

    )[0]

    return np.array(
        sims,
        dtype=np.float32
    )

# ==========================================================
# SOFTMAX
# ==========================================================

def softmax(x):

    x = np.array(
        x,
        dtype=np.float64
    )

    x = x - np.max(x)

    exp_x = np.exp(

        np.clip(
            x,
            -40,
            40
        )
    )

    probs = exp_x / (
        np.sum(exp_x) + 1e-12
    )

    return probs

# ==========================================================
# MIN-MAX NORMALIZATION
# ==========================================================

def minmax_normalize(scores):
    """Map scores to [0, 1]. Returns input unchanged if max == min."""
    scores = np.array(scores, dtype=np.float64)
    s_min = np.min(scores)
    s_max = np.max(scores)
    if s_max - s_min < 1e-12:
        return scores
    return (scores - s_min) / (s_max - s_min)

# ==========================================================
# RETRIEVAL ENTROPY
# ==========================================================

def retrieval_entropy(probs):

    probs = np.maximum(
        probs,
        1e-12
    )

    entropy = -np.sum(
        probs * np.log(probs)
    )

    return float(entropy)

# ==========================================================
# RETRIEVAL MARGIN
# ==========================================================

def retrieval_margin(scores):

    scores = np.sort(
        scores
    )[::-1]

    if len(scores) < 2:
        return 1.0

    return float(
        scores[0]
        -
        scores[1]
    )
# ==========================================================
# GINI COEFFICIENT
# ==========================================================

def gini_coefficient(probs):
    probs = np.sort(probs)
    n = len(probs)
    if n <= 1:
        return 0.0
    index = np.arange(1, n + 1)
    return float((np.sum((2 * index - n - 1) * probs)) / ((n - 1) * np.sum(probs) + 1e-12))

# ==========================================================
# RANK-WEIGHTED ENTROPY
# ==========================================================

def rank_weighted_entropy(probs):
    probs = np.sort(probs)[::-1]
    n = len(probs)
    if n <= 1:
        return 0.0
    ranks = np.arange(1, n + 1)
    weights = 1.0 / np.log2(ranks + 1)
    eps = 1e-12
    terms = - probs * np.log(probs + eps)
    weighted_sum = np.sum(weights * terms)
    uniform_p = np.ones(n) / n
    max_val = -np.sum(weights * uniform_p * np.log(uniform_p + eps))
    if max_val < 1e-12:
        return 0.0
    return float(np.clip(weighted_sum / max_val, 0.0, 1.0))

# ==========================================================
# EMBEDDING PERTURBATION CONSISTENCY
# ==========================================================

def embedding_perturbation_consistency(query, docs, original_dense_scores):
    if len(docs) == 0:
        return 1.0
    try:
        q_emb = embed_texts([query])[0]
        d_embs = batch_cached_embeddings(docs, embed_texts)
        rng = np.random.RandomState(42)
        noise = rng.normal(0, 0.05, size=q_emb.shape).astype(np.float32)
        q_emb_perturbed = q_emb + noise
        q_emb_perturbed = q_emb_perturbed / (np.linalg.norm(q_emb_perturbed) + 1e-12)
        perturbed_dense_scores = cosine_similarity([q_emb_perturbed], d_embs)[0]
        
        dot_prod = np.dot(original_dense_scores, perturbed_dense_scores)
        norm_orig = np.linalg.norm(original_dense_scores)
        norm_pert = np.linalg.norm(perturbed_dense_scores)
        cos_sim = dot_prod / (norm_orig * norm_pert + 1e-12)
        return float(cos_sim)
    except:
        return 1.0

# ==========================================================
# SPARSE-DENSE CONSISTENCY
# ==========================================================

def sparse_dense_consistency(sparse_scores, dense_scores):
    if len(sparse_scores) < 2:
        return 1.0
    try:
        std_s = np.std(sparse_scores)
        std_d = np.std(dense_scores)
        if std_s < 1e-12 or std_d < 1e-12:
            return 1.0
        corr = np.corrcoef(sparse_scores, dense_scores)[0, 1]
        if np.isnan(corr):
            return 0.0
        return float(corr)
    except:
        return 0.0

# ==========================================================
# DIFFICULTY
# ==========================================================

def difficulty_from_entropy(entropy):

    if entropy < 1.0:
        return "easy"

    elif entropy < 2.0:
        return "medium"

    return "hard"

# ==========================================================
# SEMANTIC COVERAGE
# ==========================================================

def semantic_coverage(
    docs
):

    if len(docs) <= 1:
        return 1.0

    d_embs = batch_cached_embeddings(

        docs,

        embed_texts
    )

    sim = cosine_similarity(

        d_embs,

        d_embs
    )

    upper = sim[
        np.triu_indices_from(
            sim,
            k=1
        )
    ]

    redundancy = np.mean(upper)

    coverage = (
        1.0 - redundancy
    )

    coverage = np.clip(

        coverage,

        0.0,

        1.0
    )

    return float(coverage)

# ==========================================================
# BUILD CANDIDATE POOL
# ==========================================================

def build_candidate_pool(

    query,
    docs,

    qid=None,

    final_topk=FINAL_TOPK,

    seed=None
):

    # ======================================================
    # CHUNK DOCUMENTS
    # ======================================================

    docs = chunk_documents(docs)

    # ======================================================
    # SEMANTIC COHERENCE FILTER
    # ======================================================

    docs = semantic_coherence_filter(
        docs,
        query,
        embed_texts
    )

    # ======================================================
    # EMPTY
    # ======================================================

    if len(docs) == 0:

        return {

            "candidate_docs": [],

            "entropy": 0.0,

            "margin": 0.0,

            "difficulty": "unknown",

            "coverage": 0.0,

            "sparse_scores": [],

            "dense_scores": [],

            "combined_scores": [],

            "gini_coefficient": 0.0,

            "rank_weighted_entropy": 0.0,

            "emb_consistency": 1.0,

            "sparse_dense_consistency": 1.0,

            "score_sharpness_std": 0.0,

            "score_sharpness_coef": 0.0
        }

    # ======================================================
    # SPARSE RETRIEVAL
    # ======================================================

    sparse_scores = bm25_retrieve(

        query=query,

        docs=docs
    )

    # ======================================================
    # DENSE RETRIEVAL
    # ======================================================

    dense_scores = dense_retrieve(

        query=query,

        docs=docs
    )

    # ======================================================
    # BM25 NORMALIZATION (z-score)
    # ======================================================

    sparse_std = np.std(sparse_scores)

    if sparse_std > 1e-12:
        sparse_scores = (
            sparse_scores - np.mean(sparse_scores)
        ) / sparse_std

    # ======================================================
    # DENSE NORMALIZATION (min-max)
    # ======================================================

    dense_scores = minmax_normalize(dense_scores)

    # ======================================================
    # HYBRID FUSION
    # ======================================================

    combined_scores = (

        (1 - HYBRID_ALPHA) * sparse_scores

        +

        HYBRID_ALPHA * dense_scores
    )

    combined_scores = np.array(

        combined_scores,

        dtype=np.float64
    )

    # ======================================================
    # ADAPTIVE TEMPERATURE
    # ======================================================

    top_score = np.max(combined_scores)
    mean_score = np.mean(combined_scores)
    std_score = np.std(combined_scores)
    margin_factor = float(np.clip(
        (top_score - mean_score) / (std_score + 1e-12),
        0.0,
        1.0
    ))
    tau_adaptive = UABA_TAU * (1.0 - 0.3 * margin_factor)

    # ======================================================
    # RANK-AWARE PERTURBATION
    # ======================================================
    
    ranks = np.argsort(np.argsort(-combined_scores))
    rank_penalty = 0.05 * (ranks / max(1, len(ranks)))
    perturbed_scores = combined_scores - rank_penalty

    # ======================================================
    # SCORE SHARPENING
    # ======================================================
    
    perturbed_scores = perturbed_scores * 3.0

    # ======================================================
    # TEMPERATURE SAMPLING
    # ======================================================

    probs = softmax(

        perturbed_scores

        /

        tau_adaptive
    )

    # ======================================================
    # OVERSAMPLED EXPLORATION
    # ======================================================

    rng = (
        np.random.RandomState(seed)
        if seed is not None
        else np.random
    )

    oversample_size = min(

        OVERSAMPLE_K,

        len(docs)
    )

    if DETERMINISTIC_RETRIEVAL:
        oversampled_idx = np.argsort(-combined_scores)[:oversample_size]
    else:
        oversampled_idx = rng.choice(

            np.arange(len(docs)),

            size=oversample_size,

            replace=False,

            p=probs
        )

    # ======================================================
    # STOCHASTIC SUBSET — rank-preserving sort
    # ======================================================

    oversampled_idx = oversampled_idx[
        np.argsort(-combined_scores[oversampled_idx])
    ]

    selected_idx = oversampled_idx[
        :min(
            final_topk,
            len(oversampled_idx)
        )
    ]

    # ======================================================
    # FINAL DOCS
    # ======================================================

    fused_docs = [

        docs[i]

        for i in selected_idx
    ]

    fused_scores = [

        float(combined_scores[i])

        for i in selected_idx
    ]

    from config import USE_RERANKER
    if USE_RERANKER:
        try:
            from reranker import rerank
            rerank_out = rerank(query=query, docs=fused_docs, topk=len(fused_docs))
            fused_docs = rerank_out["docs"]
            fused_scores = rerank_out["scores"]
        except Exception as e:
            print(f"[Reranker Error] {e}")

    # ======================================================
    # UNCERTAINTY (over sampled candidates)
    # ======================================================

    sampled_scores = np.array(fused_scores)

    # ======================================================
    # LOW-SCORE CHUNK SUPPRESSION
    # ======================================================

    score_mean = np.mean(sampled_scores)
    score_std = np.std(sampled_scores)
    threshold = score_mean - SUPPRESSION_FACTOR * score_std
    keep_mask = sampled_scores >= threshold

    if keep_mask.sum() >= 1:
        fused_docs = [fused_docs[i] for i in range(len(keep_mask)) if keep_mask[i]]
        fused_scores = [fused_scores[i] for i in range(len(keep_mask)) if keep_mask[i]]
        sampled_scores = sampled_scores[keep_mask]

    sampled_probs = softmax(
        sampled_scores / UABA_TAU
    )

    entropy = retrieval_entropy(
        sampled_probs
    )

    import math
    k = max(len(sampled_probs), 2)
    entropy_norm = entropy / math.log(k)
    entropy = float(np.clip(entropy_norm, 0.0, 1.0))

    margin = retrieval_margin(
        fused_scores
    )

    difficulty = (
        difficulty_from_entropy(
            entropy
        )
    )

    # ======================================================
    # EXTRA UNCERTAINTY FEATURES
    # ======================================================

    gini_coeff = gini_coefficient(sampled_probs)
    rw_entropy = rank_weighted_entropy(sampled_probs)

    fused_dense_scores = dense_retrieve(query, fused_docs) if len(fused_docs) > 0 else np.array([])
    fused_sparse_scores = bm25_retrieve(query, fused_docs) if len(fused_docs) > 0 else np.array([])

    emb_const = embedding_perturbation_consistency(query, fused_docs, fused_dense_scores)
    sd_const = sparse_dense_consistency(fused_sparse_scores, fused_dense_scores)

    score_std = float(np.std(fused_scores)) if len(fused_scores) > 0 else 0.0
    score_mean = float(np.mean(fused_scores)) if len(fused_scores) > 0 else 0.0
    score_coef = float(score_std / (score_mean + 1e-12))

    # ======================================================
    # SEMANTIC COVERAGE
    # ======================================================

    coverage = semantic_coverage(
        fused_docs
    )

    # ======================================================
    # DEBUG
    # ======================================================

    avg_tokens = np.mean([

        toklen(x)

        for x in fused_docs

    ]) if fused_docs else 0

    print(
        "\n========== "
        "STOCHASTIC RETRIEVER "
        "=========="
    )

    print(
        "Entropy:",
        round(entropy, 4)
    )

    print(
        "Coverage:",
        round(coverage, 4)
    )

    print(
        "Margin:",
        round(margin, 4)
    )

    print(
        "Gini:",
        round(gini_coeff, 4)
    )

    print(
        "Rank-Weighted Entropy:",
        round(rw_entropy, 4)
    )

    print(
        "Emb Consistency:",
        round(emb_const, 4)
    )

    print(
        "Sparse-Dense Consistency:",
        round(sd_const, 4)
    )

    print(
        "Candidates:",
        len(fused_docs)
    )

    print(
        "Avg Candidate Tokens:",
        round(avg_tokens, 2)
    )

    print(
        "Temperature:",
        round(tau_adaptive, 4)
    )

    # ======================================================
    # OUTPUT
    # ======================================================

    out = {

        "candidate_docs":
            fused_docs,

        "entropy":
            float(entropy),

        "margin":
            float(margin),

        "difficulty":
            difficulty,

        "coverage":
            float(coverage),

        "sparse_scores":
            sparse_scores.tolist(),

        "dense_scores":
            dense_scores.tolist(),

        "combined_scores":
            fused_scores,

        # Extended features
        "gini_coefficient":
            float(gini_coeff),

        "rank_weighted_entropy":
            float(rw_entropy),

        "emb_consistency":
            float(emb_const),

        "sparse_dense_consistency":
            float(sd_const),

        "score_sharpness_std":
            float(score_std),

        "score_sharpness_coef":
            float(score_coef)
    }

    return out

# ==========================================================
# DEBUG
# ==========================================================

if __name__ == "__main__":

    np.random.seed(42)

    docs = [

        (
            "Paris is the capital of France. "
            * 40
        ),

        (
            "Berlin is the capital of Germany. "
            * 40
        ),

        (
            "Tokyo is the capital of Japan. "
            * 40
        )
    ]

    query = (
        "What is the capital of France?"
    )

    out = build_candidate_pool(

        query=query,

        docs=docs
    )

    print(
        "\nEntropy:",
        out["entropy"]
    )

    print(
        "Coverage:",
        out["coverage"]
    )

    print(
        "Margin:",
        out["margin"]
    )

    print(
        "\nSelected Docs:\n"
    )

    for d in out["candidate_docs"]:

        print(
            "-",
            toklen(d),
            "tokens"
        )