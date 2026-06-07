# ==========================================================
# UABA METRICS
# ==========================================================
#
# FINAL TOKEN-ALIGNED VERSION
#
# Features
# --------
# - Exact Match
# - Token F1
# - Robust semantic coverage
# - Yes/No calibration
# - Unknown-answer handling
# - Redundancy estimation
# - Context density
# - Compression analysis
# - Utility efficiency metrics
# - Entropy-aware calibration
# - Robust aggregation
# - Canonical token accounting
#
# ==========================================================

import numpy as np

from rapidfuzz import fuzz

from collections import Counter

# ==========================================================
# TOKEN UTILS
# ==========================================================

from token_util import (
    token_length,
    document_tokens
)

# ==========================================================
# NORMALIZATION
# ==========================================================

def normalize_answer(text):

    text = str(text).lower()

    import re

    # regex extraction for common prefixes
    match = re.search(r"(?:the answer is|is:)\s*(.*)", text)
    if match:
        text = match.group(1)

    # punctuation stripping
    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    # article removal
    text = re.sub(r"\b(a|an|the)\b", " ", text)

    # whitespace cleanup
    text = " ".join(
        text.split()
    )

    return text.strip()

# ==========================================================
# TOKENIZE
# ==========================================================

def tokenize(text):

    return normalize_answer(
        text
    ).split()

# ==========================================================
# INVALID ANSWERS
# ==========================================================

INVALID_ANSWERS = {

    "unknown",

    "unclear",

    "not found",

    "insufficient information",

    "cannot determine",

    "cannot be determined",

    "not enough information"
}

# ==========================================================
# EXACT MATCH
# ==========================================================

def exact_match_score(

    prediction,
    ground_truth
):

    pred = normalize_answer(
        prediction
    )

    gold = normalize_answer(
        ground_truth
    )

    return float(
        pred == gold
    )

# ==========================================================
# TOKEN F1
# ==========================================================

def f1_score(

    prediction,
    ground_truth
):

    pred_norm = normalize_answer(
        prediction
    )

    gold_norm = normalize_answer(
        ground_truth
    )

    # ------------------------------------------------------
    # INVALID PREDICTIONS
    # ------------------------------------------------------

    if pred_norm in INVALID_ANSWERS:

        if gold_norm in INVALID_ANSWERS:
            return 1.0

        return 0.0

    pred_tokens = tokenize(
        prediction
    )

    gold_tokens = tokenize(
        ground_truth
    )

    if len(pred_tokens) == 0:
        return 0.0

    if len(gold_tokens) == 0:
        return 0.0

    common = Counter(
        pred_tokens
    ) & Counter(
        gold_tokens
    )

    num_same = sum(
        common.values()
    )

    if num_same == 0:
        return 0.0

    precision = (
        num_same
        /
        len(pred_tokens)
    )

    recall = (
        num_same
        /
        len(gold_tokens)
    )

    f1 = (
        2
        *
        precision
        *
        recall
    ) / (
        precision
        +
        recall
        +
        1e-12
    )

    return float(f1)

# ==========================================================
# ROUGE-L
# ==========================================================

def rouge_l_score(
    prediction,
    ground_truth
):

    pred_tokens = tokenize(prediction)
    gold_tokens = tokenize(ground_truth)
    
    if not pred_tokens or not gold_tokens:
        return 0.0

    m = len(pred_tokens)
    n = len(gold_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pred_tokens[i-1] == gold_tokens[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])

    lcs = dp[m][n]
    prec = lcs / m
    rec = lcs / n
    
    if prec + rec == 0:
        return 0.0

    return float((2 * prec * rec) / (prec + rec))

# ==========================================================
# YES/NO CHECK
# ==========================================================

def is_yes_no(answer):

    answer = normalize_answer(
        answer
    )

    return answer in [
        "yes",
        "no"
    ]

# ==========================================================
# CHARACTER TRIGRAM OVERLAP
# ==========================================================

def char_trigram_overlap(a, b):
    """Jaccard overlap of character trigrams between strings a and b."""
    if len(a) < 3 or len(b) < 3:
        return 0.0
    trigrams_a = set(a[i:i+3] for i in range(len(a) - 2))
    trigrams_b = set(b[i:i+3] for i in range(len(b) - 2))
    intersection = trigrams_a & trigrams_b
    union = trigrams_a | trigrams_b
    if not union:
        return 0.0
    return float(len(intersection) / len(union))

# ==========================================================
# SOFT TOKEN OVERLAP
# ==========================================================

def soft_token_overlap(answer_tokens, context_tokens):
    """
    Returns |answer_tokens ∩ context_tokens| / max(|answer_tokens|, 1).
    Always in [0.0, 1.0]. Returns 0.0 for empty answer_tokens.
    """
    if not answer_tokens:
        return 0.0
    from collections import Counter
    ans_counts = Counter(answer_tokens)
    ctx_counts = Counter(context_tokens)
    common = ans_counts & ctx_counts
    intersection = sum(common.values())
    return float(intersection / max(len(answer_tokens), 1))

# ==========================================================
# SEMANTIC COVERAGE
# ==========================================================
def context_coverage(

    answer,
    selected_docs
):

    ans_norm = normalize_answer(
        answer
    )

    if ans_norm in INVALID_ANSWERS or not ans_norm:
        return 0.0

    merged = " ".join(
        selected_docs
    )

    merged_norm = normalize_answer(
        merged
    )

    if ans_norm in merged_norm:
        return 1.0

    ans_tokens = tokenize(answer)
    ctx_tokens = tokenize(merged)

    if not ans_tokens:
        return 0.0

    common = Counter(ans_tokens) & Counter(ctx_tokens)
    overlap = float(sum(common.values()) / len(ans_tokens))

    return float(overlap)

# ==========================================================
# REDUNDANCY
# ==========================================================

def redundancy_score(
    selected_docs
):

    if len(selected_docs) <= 1:
        return 0.0

    try:
        from retriever import embed_texts
        from sklearn.metrics.pairwise import cosine_similarity
        
        embs = embed_texts(selected_docs)
        sim_matrix = cosine_similarity(embs, embs)
        
        sims = []
        for i in range(len(selected_docs)):
            for j in range(i+1, len(selected_docs)):
                sims.append(sim_matrix[i][j])
                
        if not sims:
            return 0.0
            
        return float(np.mean(sims))
    except Exception:
        # Fallback to token Jaccard if embedding fails
        token_sets = [
            set(tokenize(doc))
            for doc in selected_docs
        ]

        sims = []

        for i in range(len(token_sets)):
            for j in range(i+1, len(token_sets)):
                a = token_sets[i]
                b = token_sets[j]

                inter = len(a & b)
                union = len(a | b)

                if union == 0:
                    continue

                sims.append(
                    inter / union
                )

        if not sims:
            return 0.0

        return float(np.mean(sims))

# ==========================================================
# CONTEXT DENSITY
# ==========================================================

def context_density(
    selected_docs
):

    if not selected_docs:
        return 0.0

    merged = " ".join(
        selected_docs
    )

    toks = tokenize(
        merged
    )

    if len(toks) == 0:
        return 0.0

    unique = len(
        set(toks)
    )

    return float(
        unique / len(toks)
    )

# ==========================================================
# COMPRESSION RATIO
# ==========================================================

def context_compression_ratio(

    retrieved_docs,
    selected_docs
):

    retrieved_tokens = sum(

        document_tokens(d)

        for d in retrieved_docs
    )

    selected_tokens = sum(

        document_tokens(d)

        for d in selected_docs
    )

    if selected_tokens <= 0:
        return 0.0

    return float(

        retrieved_tokens

        /

        selected_tokens
    )

# ==========================================================
# CONTEXT UTILITY EFFICIENCY
# ==========================================================

def context_utility_efficiency(

    f1,
    used_tokens
):

    if used_tokens <= 0:
        return 0.0

    return float(
        (f1 / used_tokens) * 100.0
    )

# ==========================================================
# RETRIEVAL UTILITY ALLOCATION
# ==========================================================

def retrieval_utility_allocation_efficiency(

    coverage,
    used_tokens
):

    if used_tokens <= 0:
        return 0.0

    return float(
        coverage / used_tokens
    )

# ==========================================================
# MEAN UTILITY DENSITY
# ==========================================================

def mean_utility_density(
    density_history
):

    if not density_history:
        return 0.0

    vals = np.array(
        density_history,
        dtype=np.float32
    )

    vals = vals[
        np.isfinite(vals)
    ]

    if len(vals) == 0:
        return 0.0

    return float(
        np.mean(vals)
    )

# ==========================================================
# UTILITY GAIN PER TOKEN
# ==========================================================

def utility_gain_per_token(

    f1,
    em,
    used_tokens
):

    if used_tokens <= 0:
        return 0.0

    performance = (

        0.7 * f1

        +

        0.3 * em
    )

    return float(
        performance / used_tokens
    )

# ==========================================================
# ADAPTIVE UTILITY EFFICIENCY
# ==========================================================

def adaptive_utility_efficiency(

    f1,
    coverage,
    used_tokens
):

    if used_tokens <= 0:
        return 0.0

    return float(

        (f1 * coverage)

        /

        used_tokens
    )

# ==========================================================
# ENTROPY-CALIBRATED GAIN
# ==========================================================

def entropy_calibrated_gain(

    f1,
    entropy,
    N=1
):

    import math

    H_norm = entropy / max(
        math.log(max(N, 2)),
        1.0
    )

    H_norm = float(
        np.clip(H_norm, 0.0, 1.0)
    )

    return float(f1 * H_norm)

# ==========================================================
# TOKEN UTILIZATION
# ==========================================================

def token_utilization(

    used_tokens,
    budget
):

    if budget <= 0:
        return 0.0

    return float(
        used_tokens / budget
    )

# ==========================================================
# BUDGET EFFICIENCY
# ==========================================================

def budget_efficiency(

    f1,
    budget
):

    if budget <= 0:
        return 0.0

    return float(
        f1 / budget
    )

# ==========================================================
# ROBUSTNESS SCORE
# ==========================================================

def robustness_score(

    f1,
    redundancy,
    entropy,
    N=1
):

    import math

    H_norm = entropy / max(
        math.log(max(N, 2)),
        1.0
    )

    H_norm = float(
        np.clip(H_norm, 0.0, 1.0)
    )

    return float(
        f1 * (1 - redundancy) * (0.5 + 0.5 * H_norm)
    )

# ==========================================================
# HALLUCINATION & GROUNDING
# ==========================================================

def attribution_precision(
    prediction,
    selected_docs
):
    """
    Measures how much of the generated answer is directly 
    traceable to the selected context, serving as an anti-hallucination metric.
    """
    if not prediction or not selected_docs:
        return 0.0
        
    pred_tokens = set(tokenize(prediction))
    if not pred_tokens:
        return 0.0
        
    merged_docs = " ".join(str(d) for d in selected_docs)
    doc_tokens = set(tokenize(merged_docs))
    
    supported_tokens = pred_tokens.intersection(doc_tokens)
    
    return float(len(supported_tokens) / len(pred_tokens))

# ==========================================================
# RETRIEVAL DIAGNOSTICS
# ==========================================================

def recall_at_k(selected_docs, answer):
    ans_norm = normalize_answer(answer)
    for doc in selected_docs:
        doc_norm = normalize_answer(doc)
        if ans_norm in doc_norm or context_coverage(answer, [doc]) > 0.0:
            return 1.0
    return 0.0

def mrr_score(selected_docs, answer):
    ans_norm = normalize_answer(answer)
    for i, doc in enumerate(selected_docs):
        doc_norm = normalize_answer(doc)
        if ans_norm in doc_norm or context_coverage(answer, [doc]) > 0.0:
            return 1.0 / (i + 1.0)
    return 0.0

def ndcg_score(selected_docs, answer):
    import math
    ans_norm = normalize_answer(answer)
    dcg = 0.0
    idcg = 0.0
    num_rels = 0
    for i, doc in enumerate(selected_docs):
        doc_norm = normalize_answer(doc)
        rel = 1.0 if (ans_norm in doc_norm or context_coverage(answer, [doc]) > 0.0) else 0.0
        dcg += (rel / math.log2(i + 2.0))
        if rel > 0.0:
            num_rels += 1
            
    for i in range(num_rels):
        idcg += (1.0 / math.log2(i + 2.0))
        
    if idcg == 0.0:
        return 0.0
    return float(dcg / idcg)

# ==========================================================
# MAIN METRICS
# ==========================================================

def compute_all_metrics(

    prediction,
    answer,

    retrieved_docs,
    selected_docs,

    used_tokens,
    adaptive_budget,

    entropy,

    density_history=None,

    N=1
):

    if density_history is None:
        density_history = []

    em = exact_match_score(
        prediction,
        answer
    )

    f1 = f1_score(
        prediction,
        answer
    )

    rouge_l = rouge_l_score(
        prediction,
        answer
    )

    coverage = context_coverage(
        answer,
        selected_docs
    )

    redundancy = redundancy_score(
        selected_docs
    )

    attr_prec = attribution_precision(
        prediction,
        selected_docs
    )

    density = context_density(
        selected_docs
    )

    compression = context_compression_ratio(
        retrieved_docs,
        selected_docs
    )
    
    recall = recall_at_k(selected_docs, answer)
    mrr = mrr_score(selected_docs, answer)
    ndcg = ndcg_score(selected_docs, answer)

    cue = context_utility_efficiency(
        f1,
        used_tokens
    )

    ruae = retrieval_utility_allocation_efficiency(
        coverage,
        used_tokens
    )

    mud = mean_utility_density(
        density_history
    )

    ugt = utility_gain_per_token(
        f1,
        em,
        used_tokens
    )

    aue = adaptive_utility_efficiency(
        f1,
        coverage,
        used_tokens
    )

    ecg = entropy_calibrated_gain(
        f1,
        entropy,
        N=N
    )

    token_util = token_utilization(
        used_tokens,
        adaptive_budget
    )

    budget_eff = budget_efficiency(
        f1,
        adaptive_budget
    )

    robust = robustness_score(
        f1,
        redundancy,
        entropy,
        N=N
    )

    return {

        "em":
            float(em),

        "f1":
            float(f1),
            
        "rouge_l":
            float(rouge_l),
            
        "attribution_precision":
            float(attr_prec),

        "coverage":
            float(coverage),

        "redundancy":
            float(redundancy),

        "density":
            float(density),

        "compression_ratio":
            float(compression),
            
        "recall":
            float(recall),
            
        "mrr":
            float(mrr),
            
        "ndcg":
            float(ndcg),

        "cue":
            float(cue),

        "ruae":
            float(ruae),

        "mud":
            float(mud),

        "ugt":
            float(ugt),

        "aue":
            float(aue),

        "ecg":
            float(ecg),

        "used_tokens":
            int(used_tokens),

        "adaptive_budget":
            int(adaptive_budget),

        "token_utilization":
            float(token_util),

        "budget_efficiency":
            float(budget_eff),

        "entropy":
            float(entropy),

        "robustness":
            float(robust)
    }

# ==========================================================
# AGGREGATION
# ==========================================================

def aggregate_metrics(records):

    if not records:
        return {}

    keys = records[0].keys()

    summary = {}

    for k in keys:

        vals = []

        for r in records:

            v = r.get(k)

            if isinstance(v, (int, float)):

                vals.append(v)

        if len(vals) == 0:
            continue

        vals = np.array(
            vals,
            dtype=np.float32
        )

        summary[k] = {

            "mean":
                float(np.mean(vals)),

            "std":
                float(np.std(vals)),

            "min":
                float(np.min(vals)),

            "max":
                float(np.max(vals)),

            "median":
                float(np.median(vals))
        }

    return summary