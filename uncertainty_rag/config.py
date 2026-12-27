"""Configuration and deterministic seeding for DC-UABA experiments.

No heavy ML models or tokenizers are imported or loaded at module import time.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np


def get_device() -> str:
    """Return 'cuda' if a CUDA device is usable, else 'cpu'."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def set_all_seeds(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


@dataclass
class ExperimentConfig:
    """Central configuration for retrieval, selection, generation, grounding, and calibration."""

    # Reproducibility
    seed: int = 42
    offline: bool = True

    # Models (all verified MIT or Apache-2.0)
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    primary_slm: str = "google/flan-t5-base"
    cross_slms: List[str] = field(
        default_factory=lambda: [
            "Qwen/Qwen2.5-1.5B-Instruct",
            "HuggingFaceTB/SmolLM2-360M-Instruct",
            "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        ]
    )
    nli_model: str = "MoritzLaurer/deberta-v3-base-mnli-fever-anli"
    minicheck_model: str = "lytang/MiniCheck-DeBERTa-v3-Large"

    # Chunking & retrieval
    max_context_words: int = 256
    chunk_size: int = 64
    chunk_stride: int = 16
    min_chunk_tokens: int = 6
    hybrid_alpha: float = 0.65  # dense weight in hybrid fusion
    final_topk: int = 20
    deterministic_retrieval: bool = True
    oversample_k: int = 32
    retrieval_temp: float = 0.5
    logit_temp: float = 2.0  # temperature for calibrating MS-MARCO logits via sigmoid

    # Token budgets
    base_budgets: List[int] = field(default_factory=lambda: [128, 192, 256])
    default_budget: int = 192
    min_budget: int = 64
    max_budget: int = 448

    # DC-UABA Two-Regime Relevance-Gated Budget Allocator hyperparameters
    dc_rel_floor: float = 0.52       # below this calibrated relevance -> noise regime (contract)
    dc_contract_factor: float = 0.55 # budget multiplier in noise regime
    dc_rel_mid: float = 0.62         # sigmoid midpoint for expansion gate
    dc_rel_kappa: float = 8.0        # sigmoid sharpness for relevance gate
    dc_alpha_exp: float = 0.55       # max expansion factor when high rel & high dispersion
    dc_delta_save: float = 0.30      # max saving factor when high rel & low dispersion
    dc_disp_entropy_w: float = 0.50  # weight on retrieval entropy vs top-5 embedding dispersion

    # DC-UABA Monotone Submodular Knapsack hyperparameters
    dc_lambda_cov: float = 0.35      # weight on query-weighted facility location coverage
    dc_rel_rerank_w: float = 0.75    # weight on sigmoid(rerank_logit/logit_temp) vs dense_sim
    dc_cov_temp: float = 1.0         # softmax temperature for query-weighted node weights w_j
    dc_cost_power: float = 0.75      # rho in Delta(i|S) / cost(i)^rho
    dc_stop_density: float = 1e-4    # stop threshold after >= 1 chunk selected

    # Legacy baseline parameters
    mmr_lambda: float = 0.70
    detr_entropy_threshold: float = 0.55
    detr_min_k: int = 2
    car_min_factor: float = 0.60
    car_max_factor: float = 1.50
    uaba_orig_alpha: float = 0.20
    uaba_orig_beta: float = 0.20
    uaba_orig_gamma: float = 1.0
    uaba_orig_lambda0: float = 0.90
    uaba_orig_mu: float = 0.15
    uaba_orig_eta: float = 0.05
    uaba_orig_tau: float = 0.50

    # Generation
    max_new_tokens_extractive: int = 24
    max_new_tokens_bool: int = 8
    max_input_tokens: int = 0  # 0 = model default (768 seq2seq / 1024 causal)
    batch_size_t5: int = 8
    batch_size_nli: int = 16
    batch_size_minicheck: int = 8

    # Calibration & Conformal Risk Control
    crc_alphas: List[float] = field(default_factory=lambda: [0.05, 0.10, 0.15, 0.20])
    crc_n_splits: int = 100
    sgr_delta: float = 0.05
    f1_correct_threshold: float = 0.50

    # Paths
    cache_db_path: str = "cache/dc_uaba_cache.sqlite"
    results_dir: str = "results"
    analysis_dir: str = "analysis"
    plots_dir: str = "plots"

    # Selector sets
    all_selectors: List[str] = field(
        default_factory=lambda: [
            "TopK",
            "Greedy",
            "MMR",
            "Coverage",
            "SelectiveContext",
            "DETR",
            "CAR",
            "UABA-Orig",
            "DC-UABA",
            "DC-UABA-FixedBudget",
            "DC-UABA-MonotonicBudget",
            "DC-UABA-NoSubmodular",
            "DC-UABA-NoCoverage",
        ]
    )

    def to_dict(self) -> Dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}
