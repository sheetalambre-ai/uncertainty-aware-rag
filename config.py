# ==========================================================
# UABA CONFIG
# ==========================================================
#
# TWO-PHASE CONFIGURATION
#
# PHASE 1:
# - Intermediate validation
# - 50 randomized samples
# - 2 seeds
# - all methods
# - full analysis
#
# PHASE 2:
# - Final large-scale evaluation
# - 600+ samples
# - full statistical validation
#
# ==========================================================

import torch

# ==========================================================
# PROJECT
# ==========================================================

PROJECT_NAME = (
    "UABA"
)

PAPER_TITLE = (
    "Uncertainty-Aware Utility Optimization "
    "for Retrieval-Augmented LLM Systems"
)

VERSION = "TWO_PHASE_EXPERIMENT"

# ==========================================================
# DEVICE
# ==========================================================

DEVICE = (

    "cuda"

    if torch.cuda.is_available()

    else "cpu"
)

# ==========================================================
# GLOBAL RANDOMNESS
# ==========================================================

GLOBAL_SEED = 42

# ==========================================================
# DEBUG
# ==========================================================

DEBUG_MODE = False

# ==========================================================
# DATASETS
# ==========================================================

USE_HOTPOTQA = True

USE_TRIVIAQA = True

USE_NQ = True

USE_POPQA = True

USE_ASQA = True

USE_MUSIQUE = False

# ==========================================================
# TASK MODES
# ==========================================================

TASK_MODES = {
    "nq": "extractive",
    "triviaqa": "extractive",
    "popqa": "extractive",
    "hotpotqa": "extractive",
    "asqa": "longform_ambiguous",
    "musique": "multihop"
}

def get_task_mode(dataset_name):
    if not dataset_name:
        return "extractive"
    return TASK_MODES.get(str(dataset_name).lower(), "extractive")

# ==========================================================
# RETRIEVAL
# ==========================================================

TOPK_RETRIEVAL = 60

FINAL_TOPK = 20

HYBRID_ALPHA = 0.70

CHUNK_SIZE = 24

CHUNK_STRIDE = 12

MIN_CHUNK_SIZE = 12

USE_RERANKER = True

# ==========================================================
# EMBEDDING MODELS
# ==========================================================

EMBED_MODEL = (
    "BAAI/bge-small-en-v1.5"
)

RERANK_MODEL = (
    "BAAI/bge-reranker-base"
)

# ==========================================================
# LLM
# ==========================================================

LLM_MODEL = (
    "Qwen/Qwen2.5-1.5B-Instruct"
)

LLM_MAX_NEW_TOKENS = 256

LLM_TEMPERATURE = 0.3

LLM_TOP_P = 0.9

LLM_DO_SAMPLE = False

LLM_MAX_CONTEXT_CHARS = 4000

# ==========================================================
# TOKEN BUDGETS
# ==========================================================

BASE_BUDGETS = [

    128,

    256
]

# ==========================================================
# METHODS
# ==========================================================

METHODS = [

    # --------------------------------------------------
    # CLASSICAL
    # --------------------------------------------------

    "TopK",

    "Greedy",

    # --------------------------------------------------
    # DIVERSITY
    # --------------------------------------------------

    "MMR",

    # --------------------------------------------------
    # COVERAGE
    # --------------------------------------------------

    "Coverage",

    # --------------------------------------------------
    # COMPRESSION
    # --------------------------------------------------

    "SelectiveContext",

    # --------------------------------------------------
    # PROPOSED
    # --------------------------------------------------

    "UABA",

    "UABA-NoUncertainty",

    "UABA-NoRedundancy",

    "UABA-NoUtility",

    "UABA-FixedBudget",
    
    "DETR",
    
    "CAR"
]

# ==========================================================
# UABA PARAMETERS
# ==========================================================

#
# Adaptive Budget:
# B(q)=B0(1+αH(q)^γ)
#

UABA_ALPHA = 0.2

UABA_GAMMA = 1.0

#
# Adaptive Relevance
#

UABA_BETA = 0.2

UABA_LAMBDA0 = 0.9

#
# Redundancy penalty
#

UABA_MU = 0.15

#
# Token penalty
#

UABA_ETA = 0.05

#
# Retrieval temperature
#

UABA_TAU = 0.5

#
# Abstention threshold (entropy)
#

UABA_ABSTENTION_THRESHOLD = 0.85

#
# Uncertainty Mixing Weights
#

UABA_ENTROPY_WEIGHT = 0.5
UABA_RETRIEVAL_CERTAINTY_WEIGHT = 0.5

#
# Utility weights
#

UABA_SUPPORT_WEIGHT = 0.15
UABA_COVERAGE_WEIGHT = 0.20
UABA_NOVELTY_WEIGHT = 0.30

#
# Maximum adaptive budget
#

UABA_MAX_BUDGET = 512

# ==========================================================
# GENERATION
# ==========================================================

GENERATOR_BATCH_SIZE = 1

MAX_PROMPT_LENGTH = 4096

# ==========================================================
# CHECKPOINTING
# ==========================================================

SAVE_CHECKPOINTS = True

CHECKPOINT_DIR = (
    "checkpoints"
)

SAVE_EVERY = 10

# ==========================================================
# OUTPUT DIRS
# ==========================================================

RESULTS_DIR = (
    "results"
)

PLOTS_DIR = (
    "plots"
)

ANALYSIS_DIR = (
    "analysis"
)

EVAL_DIR = (
    "evaluation"
)

# ==========================================================
# METRICS
# ==========================================================

COMPUTE_EM = True

COMPUTE_F1 = True

COMPUTE_RUAE = True

COMPUTE_CUE = True

COMPUTE_MUD = True

COMPUTE_UGT = True

COMPUTE_AUE = True

COMPUTE_ECG = True

# ==========================================================
# ANALYSIS
# ==========================================================

ENABLE_ENTROPY_ANALYSIS = True

ENABLE_PARETO_ANALYSIS = True

ENABLE_BUDGET_ANALYSIS = True

ENABLE_METHOD_COMPARISON = True

# ==========================================================
# ENTROPY BINS
# ==========================================================

ENTROPY_BINS = [

    0.0,
    0.33,
    0.66,
    1.0
]

# ==========================================================
# PLOTTING
# ==========================================================

SAVE_PLOTS = True

PLOT_DPI = 300

# ==========================================================
# PERFORMANCE
# ==========================================================

USE_EMBEDDING_CACHE = True

USE_RETRIEVAL_CACHE = True

USE_FP16 = torch.cuda.is_available()

# ==========================================================
# LOGGING
# ==========================================================

VERBOSE = True

PRINT_EXAMPLES = False

PRINT_EVERY = 10

# ==========================================================
# ==========================================================
# PHASE 1
# INTERMEDIATE VALIDATION
# ==========================================================
# ==========================================================

INTERMEDIATE_CONFIG = {

    # ------------------------------------------------------
    # Randomized multi-dataset sanity run
    # ------------------------------------------------------

    "MAX_EXAMPLES": 200,

    # ------------------------------------------------------
    # Three seeds for stability checking
    # ------------------------------------------------------

    "RUN_SEEDS": [

        42,
        123,
        777
    ],

    # ------------------------------------------------------
    # Budget scaling validation
    # ------------------------------------------------------

    "BASE_BUDGETS": [

        128,

        256
    ],

    # ------------------------------------------------------
    # Full method comparison
    # ------------------------------------------------------

    "METHODS": [

        "TopK",

        "Greedy",

        "MMR",

        "Coverage",

        "SelectiveContext",

        "DETR",

        "CAR",

        "UABA",

        "UABA-NoUncertainty",

        "UABA-NoRedundancy",

        "UABA-NoUtility",

        "UABA-FixedBudget"
        
    ],

    # ------------------------------------------------------
    # Full pipeline validation
    # ------------------------------------------------------

    "USE_RERANKER": True,

    "SAVE_PLOTS": True,

    "ENABLE_ENTROPY_ANALYSIS": True,

    "ENABLE_PARETO_ANALYSIS": True,

    "ENABLE_BUDGET_ANALYSIS": True,

    "ENABLE_METHOD_COMPARISON": True
}

# ==========================================================
# ==========================================================
# PHASE 2
# FINAL LARGE-SCALE EVALUATION
# ==========================================================
# ==========================================================

FINAL_EVALUATION_CONFIG = {

    # ------------------------------------------------------
    # Final benchmark scale
    # ------------------------------------------------------

    "MAX_EXAMPLES": 600,

    # ------------------------------------------------------
    # Final statistical robustness
    # ------------------------------------------------------

    "RUN_SEEDS": [

        42,
        
        123,
        
        777,
        
        2024,
        
        999
    ],

    # ------------------------------------------------------
    # Final budgets
    # ------------------------------------------------------

    "BASE_BUDGETS": [

        128,

        256
    ],

    # ------------------------------------------------------
    # Final methods
    # ------------------------------------------------------

    "METHODS": [
        "TopK",
        "Greedy",
        "MMR",
        "Coverage",
        "SelectiveContext",
        "DETR",
        "CAR",
        "UABA",
        "UABA-NoUncertainty",
        "UABA-NoRedundancy",
        "UABA-NoUtility",
        "UABA-FixedBudget"
    ],

    # ------------------------------------------------------
    # Full scientific evaluation
    # ------------------------------------------------------

    "USE_RERANKER": True,

    "SAVE_PLOTS": True,

    "ENABLE_ENTROPY_ANALYSIS": True,

    "ENABLE_PARETO_ANALYSIS": True,

    "ENABLE_BUDGET_ANALYSIS": True,

    "ENABLE_METHOD_COMPARISON": True
}

# ==========================================================
# ==========================================================
# PHASE 1.5
# LIGHT INTERMEDIATE
# ==========================================================
# ==========================================================

LIGHT_INTERMEDIATE_CONFIG = {
    "MAX_EXAMPLES": 50,
    "RUN_SEEDS": [42, 123],
    "BASE_BUDGETS": [128, 256],
    "METHODS": [
        "TopK",
        "Greedy",
        "MMR",
        "Coverage",
        "SelectiveContext",
        "DETR",
        "CAR",
        "UABA",
        "UABA-NoUncertainty",
        "UABA-NoRedundancy",
        "UABA-NoUtility",
        "UABA-FixedBudget"
    ],
    "USE_RERANKER": True,
    "SAVE_PLOTS": True,
    "ENABLE_ENTROPY_ANALYSIS": True,
    "ENABLE_PARETO_ANALYSIS": True,
    "ENABLE_BUDGET_ANALYSIS": True,
    "ENABLE_METHOD_COMPARISON": True
}

# ==========================================================
# ACTIVE CONFIG
# ==========================================================
#
# CHANGE THIS ONLY
#
# OPTIONS:
# - LIGHT_INTERMEDIATE_CONFIG
# - INTERMEDIATE_CONFIG
# - FINAL_EVALUATION_CONFIG
#
# ==========================================================

ACTIVE_CONFIG = FINAL_EVALUATION_CONFIG

# EVAL_SPLIT: Split to evaluate on ("test" or "dev"). Set to "dev" for tuning and "test" for final run.
EVAL_SPLIT = "test"

# ==========================================================
# APPLY ACTIVE CONFIG
# ==========================================================

MAX_EXAMPLES = ACTIVE_CONFIG["MAX_EXAMPLES"]

RUN_SEEDS = ACTIVE_CONFIG["RUN_SEEDS"]

BASE_BUDGETS = ACTIVE_CONFIG["BASE_BUDGETS"]

METHODS = ACTIVE_CONFIG["METHODS"]

USE_RERANKER = ACTIVE_CONFIG["USE_RERANKER"]

SAVE_PLOTS = ACTIVE_CONFIG["SAVE_PLOTS"]

ENABLE_ENTROPY_ANALYSIS = (
    ACTIVE_CONFIG["ENABLE_ENTROPY_ANALYSIS"]
)

ENABLE_PARETO_ANALYSIS = (
    ACTIVE_CONFIG["ENABLE_PARETO_ANALYSIS"]
)

ENABLE_BUDGET_ANALYSIS = (
    ACTIVE_CONFIG["ENABLE_BUDGET_ANALYSIS"]
)

ENABLE_METHOD_COMPARISON = (
    ACTIVE_CONFIG["ENABLE_METHOD_COMPARISON"]
)

# ==========================================================
# SUMMARY
# ==========================================================

if __name__ == "__main__":

    print(
        "\n========== "
        "UABA CONFIG "
        "==========\n"
    )

    print("Project:", PROJECT_NAME)

    print("Version:", VERSION)

    print("Device:", DEVICE)

    print("LLM:", LLM_MODEL)

    print("Active Config:")

    if ACTIVE_CONFIG == INTERMEDIATE_CONFIG:

        print("INTERMEDIATE_CONFIG")

    else:

        print("FINAL_EVALUATION_CONFIG")

    print("Examples:", MAX_EXAMPLES)

    print("Seeds:", RUN_SEEDS)

    print("Budgets:", BASE_BUDGETS)

    print("Methods:", METHODS)

    print(
        "\nConfig loaded successfully.\n"
    )