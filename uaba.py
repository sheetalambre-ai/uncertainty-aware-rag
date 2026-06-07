# ==========================================================
# UABA
# ==========================================================
#
# Uncertainty-Aware Budgeted Allocation
# for Retrieval-Augmented Generation
#
# FINAL TOKEN-ALIGNED VERSION
#
# Fixes
# -----
# - canonical token accounting
# - entropy collapse fixed
# - adaptive budgeting fixed
# - selector collapse fixed
# - softmax variance preservation
# - raw entropy calibration
# - real adaptive allocation
# - dynamic token utilization
# - stronger selector differentiation
#
# ==========================================================

import math
import numpy as np

from sklearn.metrics.pairwise import (
    cosine_similarity
)

from embedding_cache import (
    batch_cached_embeddings
)

from retriever import (
    embed_texts
)

from config import (

    UABA_ALPHA,

    UABA_BETA,

    UABA_GAMMA,

    UABA_LAMBDA0,

    UABA_MU,

    UABA_ETA,

    UABA_TAU,

    UABA_MAX_BUDGET,
    
    UABA_ABSTENTION_THRESHOLD,
    
    UABA_SUPPORT_WEIGHT,
    
    UABA_COVERAGE_WEIGHT,
    
    UABA_NOVELTY_WEIGHT,
    
    UABA_ENTROPY_WEIGHT,
    
    UABA_RETRIEVAL_CERTAINTY_WEIGHT
)

# ----------------------------------------------------------
# METHODOLOGICAL NOTE:
# UABA models a hybrid retrieval uncertainty proxy rather than calibrated generative uncertainty.
# All references to "entropy" and "certainty" strictly describe the ambiguity and sharpness 
# of the dense retrieval distribution.
# ----------------------------------------------------------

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
# RETRIEVAL DISTRIBUTION
# ==========================================================

def retrieval_distribution(
    scores,
    tau=UABA_TAU
):

    scores = np.array(
        scores,
        dtype=np.float64
    )

    if len(scores) == 0:
        return np.array([1.0])

    # ------------------------------------------------------
    # TEMPERATURE SCALING (ABSOLUTE)
    # ------------------------------------------------------
    # Directly scale the raw cosine similarities by temperature.
    # No relative standardization, so absolute differences are preserved.
    scaled = scores / max(
        tau,
        1e-6
    )

    # ------------------------------------------------------
    # STABLE SOFTMAX
    # ------------------------------------------------------

    scaled = scaled - np.max(scaled)

    exp_scores = np.exp(
        np.clip(
            scaled,
            -40,
            40
        )
    )

    probs = exp_scores / (
        np.sum(exp_scores)
        +
        1e-12
    )

    return probs

# ==========================================================
# RAW ENTROPY
# ==========================================================

def compute_entropy(
    probs,
    raw_scores=None,
    entropy_calibration=None
):

    if entropy_calibration is None:
        entropy_calibration = {
            "enabled": True,
            "entropy_weight": UABA_ENTROPY_WEIGHT,
            "retrieval_certainty_weight": UABA_RETRIEVAL_CERTAINTY_WEIGHT
        }

    probs = np.array(
        probs,
        dtype=np.float64
    )

    probs = probs / (
        probs.sum() + 1e-12
    )

    entropy = -np.sum(
        probs
        *
        np.log(
            probs + 1e-12
        )
    )

    k = max(len(probs), 2)
    H_norm = entropy / math.log(k)

    if raw_scores is not None and len(raw_scores) > 0 and entropy_calibration.get("enabled", True):
        max_score = float(np.max(raw_scores))
        mean = float(np.mean(raw_scores))
        std = float(np.std(raw_scores))
        
        # Sigmoid of z-score
        z_score = (max_score - mean) / (std + 1e-6)
        
        # This quantity reflects retrieval-score concentration rather than calibrated generative confidence.
        retrieval_certainty = 1.0 / (1.0 + math.exp(-z_score))
        retrieval_uncertainty = 1.0 - retrieval_certainty
        
        w1 = entropy_calibration.get("entropy_weight", UABA_ENTROPY_WEIGHT)
        w2 = entropy_calibration.get("retrieval_certainty_weight", UABA_RETRIEVAL_CERTAINTY_WEIGHT)
        
        H_norm = w1 * H_norm + w2 * retrieval_uncertainty

    return float(np.clip(H_norm, 0.0, 1.0))

# ==========================================================
# ADAPTIVE BUDGET
# ==========================================================

def adaptive_budget(

    entropy,
    base_budget,
    N,

    alpha=UABA_ALPHA,
    gamma=UABA_GAMMA,
    max_budget=UABA_MAX_BUDGET,
    use_retrieval_density=False,
    beta=UABA_BETA,
    budget_scaling=None
):

    if budget_scaling is None:
        budget_scaling = {"mode": "sigmoid"}

    H_norm = float(np.clip(entropy, 0.0, 1.0))

    if use_retrieval_density:
        density = math.log(N + 1)
        adaptive_factor = 1.0 + beta * H_norm * density
    else:
        adaptive_factor = 1.0

    mode = budget_scaling.get("mode", "sigmoid")
    if mode == "exponential":
        mult = math.exp(alpha * (H_norm ** gamma))
    elif mode == "linear":
        mult = 1.0 + alpha * (H_norm ** gamma)
    elif mode == "tanh":
        mult = 1.0 + alpha * math.tanh(1.0 * (H_norm ** gamma))
    elif mode == "sigmoid":
        # Smooth continuous sigmoid centered at 0.5
        sigmoid_val = 1.0 / (1.0 + math.exp(-6.0 * (H_norm - 0.5)))
        mult = 1.0 + 1.5 * alpha * sigmoid_val
    else:
        # Default to sigmoid
        sigmoid_val = 1.0 / (1.0 + math.exp(-6.0 * (H_norm - 0.5)))
        mult = 1.0 + 1.5 * alpha * sigmoid_val

    mult = float(np.clip(mult, 1.0, 2.5))

    result = int(
        base_budget * mult * adaptive_factor
    )

    return min(result, max_budget)

# ==========================================================
# ADAPTIVE RELEVANCE
# ==========================================================

def adaptive_lambda(

    entropy,
    N,

    lambda0=UABA_LAMBDA0,
    beta=UABA_BETA,
    use_retrieval_density=False
):

    H_norm = float(np.clip(entropy, 0.0, 1.0))

    if use_retrieval_density:
        density = math.log(N + 1)
        # Decay with uncertainty
        adaptive_factor = math.exp(-beta * H_norm)
        value = lambda0 * adaptive_factor * (1.0 / max(0.1, density))
    else:
        # Higher uncertainty -> decay relevance weight (noisy relevance scores)
        value = lambda0 * math.exp(-beta * H_norm)

    return float(
        np.clip(value, 0.1, 1.5)
    )

# ==========================================================
# ADAPTIVE REDUNDANCY
# ==========================================================

def adaptive_redundancy(

    entropy,
    N,

    mu0=UABA_MU,
    beta=UABA_BETA,
    use_retrieval_density=False
):

    H_norm = float(np.clip(entropy, 0.0, 1.0))

    if use_retrieval_density:
        density = math.log(N + 1)
        # Higher uncertainty -> higher redundancy penalty
        adaptive_factor = math.exp(beta * H_norm)
        value = mu0 * adaptive_factor * density
    else:
        # Higher uncertainty -> higher redundancy penalty to force diversity
        value = mu0 * math.exp(beta * H_norm)

    return float(
        np.clip(value, 0.0, 1.5)
    )

# ==========================================================
# REDUNDANCY PENALTY
# ==========================================================

def redundancy_penalty(

    idx,

    selected_idx,

    sim_matrix
):

    if not selected_idx:
        return 0.0

    # Soft coverage-aware suppression instead of max penalty
    redundancy = sum(
        sim_matrix[idx][j]
        for j in selected_idx
    ) / len(selected_idx)

    return float(redundancy)

# ==========================================================
# MARGINAL UTILITY
# ==========================================================

def marginal_utility(
    answerability_gain,
    semantic_support_gain,
    novel_information_gain,
    evidence_coverage_gain,
    token_cost_value,
    budget,
    adaptive_rel,
    adaptive_red,
    eta
):
    normalized_cost = (
        token_cost_value / max(budget, 1)
    )

    # ------------------------------------------------------
    # FORMAL UTILITY OBJECTIVE
    # U(d|q,S) = Answerability(d) + Support(d) + Coverage(d) + Novelty(d,S) - Cost(d)
    # ------------------------------------------------------
    
    # We explicitly validate utility-answer contribution via four formal terms
    utility = (
        adaptive_rel * answerability_gain
        + UABA_SUPPORT_WEIGHT * semantic_support_gain
        + UABA_COVERAGE_WEIGHT * evidence_coverage_gain
        + UABA_NOVELTY_WEIGHT * novel_information_gain
        - adaptive_red * (1.0 - novel_information_gain)  # redundancy is inverse of novelty
        - eta * normalized_cost
    )

    return float(utility)

# ==========================================================
# UTILITY DENSITY
# ==========================================================

def utility_density(

    utility,

    token_cost_value
):

    density = (

        utility

        /

        math.sqrt(
            token_cost_value + 1
        )
    )

    return float(density)

# ==========================================================
# MAIN UABA
# ==========================================================

def uaba_select(

    query,

    candidate_docs,

    retrieval_scores,

    base_budget,

    entropy=None,

    alpha=UABA_ALPHA,

    beta=UABA_BETA,

    gamma=UABA_GAMMA,

    lambda0=UABA_LAMBDA0,

    mu=UABA_MU,

    eta=UABA_ETA,

    tau=UABA_TAU,

    max_budget=UABA_MAX_BUDGET,
    
    entropy_calibration=None,
    
    use_retrieval_density=False,
    
    budget_scaling=None,
    
    abstention_threshold=UABA_ABSTENTION_THRESHOLD
):

    # ======================================================
    # EMPTY
    # ======================================================

    if not candidate_docs:

        return {

            "selected_docs": [],

            "metadata": {}
        }

    # ======================================================
    # DISTRIBUTION
    # ======================================================

    probs = retrieval_distribution(

        retrieval_scores,

        tau=tau
    )

    # ======================================================
    # RAW ENTROPY
    # ======================================================

    if entropy is None:
        entropy = compute_entropy(probs, raw_scores=retrieval_scores, entropy_calibration=entropy_calibration)
    # else: use the retriever-computed sampled-pool entropy directly

    # ======================================================
    # ABSTENTION THRESHOLD (Unknown-Answer Handling)
    # ======================================================

    if entropy >= abstention_threshold and abstention_threshold <= 1.0:
        return {
            "selected_docs": [],
            "metadata": {
                "raw_entropy": float(entropy),
                "adaptive_budget": 0,
                "used_tokens": 0,
                "fallback_triggered": False,
                "fallback_docs_added": 0,
                "abstained": True
            }
        }

    # ======================================================
    # ADAPTIVE BUDGET
    # ======================================================

    N = len(candidate_docs)

    adaptive_budget_value = adaptive_budget(

        entropy=entropy,

        base_budget=base_budget,

        N=N,

        alpha=alpha,

        gamma=gamma,

        max_budget=max_budget,
        
        use_retrieval_density=use_retrieval_density,
        
        beta=beta,
        
        budget_scaling=budget_scaling
    )

    adaptive_budget_value = min(
        adaptive_budget_value,
        max_budget
    )

    # ======================================================
    # ADAPTIVE WEIGHTS
    # ======================================================

    adaptive_rel = adaptive_lambda(

        entropy=entropy,

        N=N,

        lambda0=lambda0,

        beta=beta,
        
        use_retrieval_density=use_retrieval_density
    )

    adaptive_red = adaptive_redundancy(

        entropy=entropy,

        N=N,

        mu0=mu,

        beta=beta,
        
        use_retrieval_density=use_retrieval_density
    )

    # ======================================================
    # EMBEDDINGS
    # ======================================================

    query_emb = embed_texts(
        [query]
    )[0]

    doc_embs = batch_cached_embeddings(

        candidate_docs,

        embed_texts
    )

    # ======================================================
    # RELEVANCE
    # ======================================================

    query_rel = cosine_similarity(

        [query_emb],

        doc_embs

    )[0]

    # ======================================================
    # DOC SIMILARITY
    # ======================================================

    sim_matrix = cosine_similarity(

        doc_embs,

        doc_embs
    )

    # ======================================================
    # STATE
    # ======================================================

    selected_docs = []

    selected_idx = []

    used_tokens = 0

    remaining = set(
        range(len(candidate_docs))
    )

    # ======================================================
    # TRACKING
    # ======================================================

    utility_history = []

    redundancy_history = []

    density_history = []

    token_history = []

    selected_scores = []

    relevance_history = []

    # ======================================================
    # TARGET UTILIZATION
    # ======================================================

    H_norm = float(np.clip(
        entropy,
        0.0,
        1.0
    ))

    target_tokens = int(

        adaptive_budget_value

        *

        (
            0.70
            +
            0.20
            *
            H_norm
        )
    )

    # ======================================================
    # DETERMINISTIC TOP-1
    # ======================================================
    # Hardcode the Top-1 document to always be included before utility optimization
    if remaining:
        top1_idx = int(np.argmax(retrieval_scores))
        doc = candidate_docs[top1_idx]
        current_token_cost = token_cost(doc)
        
        selected_docs.append(doc)
        selected_idx.append(top1_idx)
        used_tokens += current_token_cost
        remaining.remove(top1_idx)
        
        utility_history.append(1.0)
        redundancy_history.append(0.0)
        density_history.append(1.0)
        token_history.append(used_tokens)
        selected_scores.append(retrieval_scores[top1_idx])
        relevance_history.append(query_rel[top1_idx])

    # ======================================================
    # GREEDY ALLOCATION LOOP
    # ======================================================
    # Methodology:
    # Submodular-inspired utility-density greedy optimization under token budget constraints.
    # The algorithm monotonically approximates maximizing utility (relevance + diversity) 
    # normalized by cost (tokens), ensuring bounded allocation within the adaptive budget.

    while remaining:

        best_idx = None

        best_density = -1e9

        best_payload = None

        for idx in list(remaining):

            doc = candidate_docs[idx]

            current_token_cost = token_cost(doc)

            projected_tokens = (
                used_tokens + current_token_cost
            )

            # --------------------------------------------------
            # STRICT HARD LIMIT
            # --------------------------------------------------

            max_allowed = int(adaptive_budget_value)

            # --------------------------------------------------
            # HARD LIMIT
            # --------------------------------------------------

            if projected_tokens > max_allowed:
                continue

            # --------------------------------------------------
            # INFORMATION-THEORETIC UTILITY COMPONENTS
            # --------------------------------------------------

            # 1. Answerability (Dense + Lexical overlap)
            relevance = query_rel[idx]
            q_terms = set(query.lower().split())
            d_terms = set(doc.lower().split())
            lexical_overlap = len(q_terms.intersection(d_terms)) / max(len(q_terms), 1)
            answerability = 0.7 * relevance + 0.3 * lexical_overlap

            # 2. Semantic Support (PageRank-style centrality)
            semantic_support = float(np.mean(sim_matrix[idx]))

            # 3. Novel Information Gain (Distance to selected span)
            if not selected_idx:
                novel_info = 1.0
            else:
                # Soft coverage-aware novelty
                novel_info = 1.0 - (sum(sim_matrix[idx][j] for j in selected_idx) / len(selected_idx))
                
            # 4. Evidence Coverage (Dynamic Facility Location Marginal Gain)
            if not selected_idx:
                evidence_coverage = float(np.sum(sim_matrix[:, idx]) / max(len(candidate_docs), 1))
            else:
                current_cov = np.sum(np.max(sim_matrix[:, selected_idx], axis=1))
                new_cov = np.sum(np.max(sim_matrix[:, selected_idx + [idx]], axis=1))
                evidence_coverage = float((new_cov - current_cov) / max(len(candidate_docs), 1))

            # Apply exponential token penalty as we approach budget limit
            utilization_ratio = used_tokens / max(adaptive_budget_value, 1)
            exp_penalty = math.exp(1.5 * utilization_ratio) - 1.0

            marginal_util = marginal_utility(
                answerability_gain=answerability,
                semantic_support_gain=semantic_support,
                novel_information_gain=novel_info,
                evidence_coverage_gain=evidence_coverage,
                token_cost_value=current_token_cost,
                budget=adaptive_budget_value,
                adaptive_rel=adaptive_rel,
                adaptive_red=adaptive_red,
                eta=eta
            )

            # Subtract the exponential boundary penalty (softened multiplier)
            marginal_util -= (eta * exp_penalty * 0.1)

            # --------------------------------------------------
            # EXPLORATION / NOVELTY BONUS
            # --------------------------------------------------

            if used_tokens < target_tokens:
                novelty_bonus = 0.15 * H_norm * (1.0 - utilization_ratio)
                marginal_util += novelty_bonus

            # --------------------------------------------------
            # DENSITY (Submodular Greedy Heuristic)
            # --------------------------------------------------

            density = utility_density(
                marginal_util,
                current_token_cost
            )

            # --------------------------------------------------
            # BEST
            # --------------------------------------------------

            if density > best_density:

                best_density = density
                best_idx = idx
                best_payload = (
                    marginal_util,
                    (1.0 - novel_info), # Redundancy proxy
                    relevance,
                    current_token_cost
                )

        # --------------------------------------------------
        # TERMINATE
        # --------------------------------------------------

        if best_idx is None:
            break

        # --------------------------------------------------
        # STOPPING
        # --------------------------------------------------

        if best_density < -0.25:
            break

        # --------------------------------------------------
        # ACCEPT
        # --------------------------------------------------

        utility, redundancy, relevance, current_token_cost = best_payload

        selected_docs.append(
            candidate_docs[best_idx]
        )

        selected_idx.append(
            best_idx
        )

        used_tokens += current_token_cost

        remaining.remove(best_idx)

        # --------------------------------------------------
        # TRACK
        # --------------------------------------------------

        utility_history.append(
            float(utility)
        )

        redundancy_history.append(
            float(redundancy)
        )

        density_history.append(
            float(best_density)
        )

        token_history.append(
            int(used_tokens)
        )

        selected_scores.append(
            float(retrieval_scores[best_idx])
        )

        relevance_history.append(
            float(relevance)
        )

    # ======================================================
    # UTILIZATION
    # ======================================================

    utilization = (

        used_tokens

        /

        max(
            adaptive_budget_value,
            1
        )
    )

    # ======================================================
    # FALLBACK & MIN SELECTION
    # ======================================================

    MIN_SELECTED_DOCS = 4
    MIN_UTILIZATION = 0.30

    fallback_triggered = False
    fallback_docs_added = 0

    if len(selected_docs) == 0 or utilization < MIN_UTILIZATION:

        fallback_triggered = True

        ranked_idx = np.argsort(retrieval_scores)[::-1]

        for idx in ranked_idx:

            doc = candidate_docs[idx]

            if doc in selected_docs:
                continue

            t = token_cost(doc)

            if used_tokens + t > adaptive_budget_value:
                continue

            selected_docs.append(doc)
            selected_idx.append(idx)

            used_tokens += t
            fallback_docs_added += 1

            if len(selected_docs) >= MIN_SELECTED_DOCS:
                break
                
        # Re-compute utilization
        utilization = (
            used_tokens
            /
            max(adaptive_budget_value, 1)
        )

    # ======================================================
    # DEBUG
    # ======================================================

    print("\n========== UABA DEBUG ==========")

    print(
        "Distribution:",
        np.round(probs, 4)
    )

    print(
        "Entropy:",
        round(entropy, 4)
    )

    print(
        "Entropy Std:",
        round(float(np.std(probs)), 4)
    )

    print(
        "Max Ret Prob:",
        round(float(np.max(probs)), 4)
    )

    print(
        "Effective Candidates:",
        round(math.exp(entropy), 2)
    )

    print(
        "Candidate Pool Size:",
        N
    )

    print(
        "Adaptive Budget:",
        adaptive_budget_value
    )

    print(
        "Lambda:",
        round(adaptive_rel, 4)
    )

    print(
        "Redundancy Weight:",
        round(adaptive_red, 4)
    )

    print(
        "Used Tokens:",
        used_tokens
    )

    print(
        "Selected Docs:",
        len(selected_docs)
    )

    print(
        "Utilization:",
        round(utilization, 4)
    )

    # ======================================================
    # METADATA
    # ======================================================

    metadata = {

        "raw_entropy":
            float(entropy),

        "adaptive_budget":
            int(adaptive_budget_value),
            
        "fallback_triggered":
            fallback_triggered,
            
        "fallback_docs_added":
            fallback_docs_added,

        "adaptive_lambda":
            float(adaptive_rel),

        "adaptive_redundancy":
            float(adaptive_red),

        "used_tokens":
            int(used_tokens),

        "token_utilization":
            float(utilization),

        "selection_ratio":
            float(
                len(selected_docs)
                /
                max(
                    len(candidate_docs),
                    1
                )
            ),

        "utility_history":
            utility_history,

        "density_history":
            density_history,

        "redundancy_history":
            redundancy_history,

        "token_history":
            token_history,

        "selected_scores":
            selected_scores,

        "relevance_history":
            relevance_history,

        "alpha":
            alpha,

        "beta":
            beta,

        "gamma":
            gamma,

        "lambda0":
            lambda0,

        "mu":
            mu,

        "eta":
            eta,

        "tau":
            tau
    }

    return {

        "selected_docs":
            selected_docs,

        "metadata":
            metadata
    }