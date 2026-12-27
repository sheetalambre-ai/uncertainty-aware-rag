"""Top-level config shim delegating to `uncertainty_rag.config` (verified MIT / Apache-2.0 models only)."""

from uncertainty_rag.config import ExperimentConfig, get_device, set_all_seeds

_DEFAULT = ExperimentConfig()

PROJECT_NAME = "NCD-Gate / DC-UABA"
VERSION = "0.2.0"
DEVICE = get_device()
GLOBAL_SEED = _DEFAULT.seed

EMBED_MODEL = _DEFAULT.embed_model
RERANK_MODEL = _DEFAULT.rerank_model
LLM_MODEL = _DEFAULT.primary_slm
CROSS_SLMS = _DEFAULT.cross_slms
NLI_MODEL = _DEFAULT.nli_model
MINICHECK_MODEL = _DEFAULT.minicheck_model

MAX_CONTEXT_WORDS = _DEFAULT.max_context_words
CHUNK_SIZE = _DEFAULT.chunk_size
CHUNK_STRIDE = _DEFAULT.chunk_stride
HYBRID_ALPHA = _DEFAULT.hybrid_alpha
FINAL_TOPK = _DEFAULT.final_topk
BASE_BUDGETS = _DEFAULT.base_budgets
RESULTS_DIR = _DEFAULT.results_dir
ANALYSIS_DIR = _DEFAULT.analysis_dir
PLOTS_DIR = _DEFAULT.plots_dir
__all__ = [
    "ExperimentConfig",
    "get_device",
    "set_all_seeds",
    "EMBED_MODEL",
    "RERANK_MODEL",
    "LLM_MODEL",
    "CROSS_SLMS",
    "NLI_MODEL",
    "MINICHECK_MODEL",
]
