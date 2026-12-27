# Reproducibility Guide — Uncertainty-RAG / NCD-Gate (v0.3.0)

This guide gives exact commands, environment details, seeds, split files, cache schema, and output locations to reproduce every pilot v2 artifact **without overwriting any prior results**.

---

## 1. Environment & Offline Setup

- **OS:** Windows (`win32`, PowerShell 5.1)
- **Python:** `3.10.10`
- **Compute:** CPU-only inside the audited sandbox (`torch 2.5.1+cu121` installed; CUDA unavailable inside sandbox).
- **Key libraries:** `transformers 4.41.0`, `sentence-transformers 3.0.0`, `datasets 2.19.0`, `scikit-learn 1.4.2`, `scipy 1.13.0`, `numpy 1.26.4`, `pandas 2.2.2`, `rank-bm25 0.2.2`, `pytest 9.0.3`, `matplotlib 3.9.0`, `seaborn 0.13.2`.
- **Locally cached models (zero downloads required; all MIT / Apache 2.0):**
  - `BAAI/bge-small-en-v1.5` (MIT)
  - `cross-encoder/ms-marco-MiniLM-L-6-v2` (Apache 2.0)
  - `google/flan-t5-base` (Apache 2.0)
  - `Qwen/Qwen2.5-1.5B-Instruct` (Apache 2.0)
  - `HuggingFaceTB/SmolLM2-1.7B-Instruct` (Apache 2.0 — cached locally; see `EXPERIMENT_LOG.md` for CPU probe results)
  - `MoritzLaurer/deberta-v3-base-mnli-fever-anli` (MIT)
  - `lytang/MiniCheck-DeBERTa-v3-Large` (MIT — held-out evaluator only)
- **Locally cached datasets (CC BY-SA 3.0/4.0):** `rajpurkar/squad_v2`, `hotpot_qa` (`fullwiki`), `google/boolq`.

Always set offline environment variables before running commands in PowerShell:

```powershell
$env:TRANSFORMERS_OFFLINE='1'
$env:HF_HUB_OFFLINE='1'
$env:HF_DATASETS_OFFLINE='1'
```

---

## 2. Frozen Configuration & Determinism

- **Master seed:** `42` (`set_all_seeds(42)` across `random`, `numpy`, `PYTHONHASHSEED`, and `torch`).
- **Passage truncation limit:** `max_context_words = 320` (full passages, zero gold-answer loss verified by `validate_dataset_integrity`).
- **Split mode:** `--split-mode isolated` (`load_and_split_benchmark_corpus` + `validate_zero_split_leakage`):
  - `squad_v2`: Wikipedia articles AND hard-negative pools strictly partitioned before sampling (`dev=30% / cal=20% / test=50%`).
  - `boolq`: unique passage texts AND hard-negative pools strictly partitioned before sampling.
  - `hotpotqa_multihop` & `hotpotqa_fullwiki`: grouped by question ID and stratified by `num_supporting_present` (`0/1/2`).
- **Exact split manifests saved at:**
  - `results/pilot_v2/splits_flan_t5_pilot_v2.json`
  - `results/pilot_v2/splits_qwen15b_pilot_v2.json`
- **Dev-only tuning:** LogisticRegression `C in (0.01, 0.05, 0.1, 0.5, 1.0)` selected via `GroupKFold(n_splits=5)` minimizing dev-OOF Brier score; `tau_stop` and `tau_futile` tuned on dev-OOF predictions maximizing `mean(F1) - cost_penalty * (mean(slm_calls) - 1)`. Default `cost_penalty = 0.025`; frontier sweep over `(0.0, 0.01, 0.025, 0.05)`.
- **CRC calibration:** Split Question-CRC and Split Cluster-CRC calibrated strictly on `cal` for `alpha in (0.10, 0.15, 0.20, 0.30)`.
- **SQLite Cache (`cache/dc_uaba_cache.sqlite`, gitignored):** WAL-mode atomic key-value store with namespaces `emb:*`, `rerank:*`, `gen:*`, `nli:*`, `minicheck:*`. New `rerank:*` and `nli:*` entries persist `latency_ms` alongside scores so cached reruns report realistic uncached compute latency.

---

## 3. Exact Commands to Reproduce Everything

### 3.1 Unit & Regression Test Suite (30 tests)

```powershell
$env:TRANSFORMERS_OFFLINE='1'; $env:HF_HUB_OFFLINE='1'; $env:HF_DATASETS_OFFLINE='1'
python -m pytest -v
```

### 3.2 Pilot v2 Runs (Independent Output Directories — Do Not Overwrite `*_portion`)

```powershell
# Pilot A — google/flan-t5-base (n_total=240: dev=72, cal=48, test=120, depths=[1,2,4,6], max_ctx=384)
python run_nested_benchmark.py --model google/flan-t5-base --n-per-dataset 60 --depths 1 2 4 6 --max-context-tokens 384 --output-dir results/pilot_v2 --analysis-dir analysis/pilot_v2 --tag flan_t5_pilot_v2 --seed 42 --skip-minicheck --split-mode isolated

# Instant re-evaluation from cached CSVs (all 2025-2026 baselines, ethical metrics, CRC audit, cost frontier, bootstrap CIs)
python run_nested_benchmark.py --model google/flan-t5-base --n-per-dataset 60 --depths 1 2 4 6 --max-context-tokens 384 --output-dir results/pilot_v2 --analysis-dir analysis/pilot_v2 --tag flan_t5_pilot_v2 --seed 42 --split-mode isolated --re-eval-only

# Pilot B — Qwen/Qwen2.5-1.5B-Instruct (n_total=48: dev=14, cal=10, test=24, depths=[1,2,4], max_ctx=320)
python run_nested_benchmark.py --model Qwen/Qwen2.5-1.5B-Instruct --n-per-dataset 12 --depths 1 2 4 --max-context-tokens 320 --output-dir results/pilot_v2 --analysis-dir analysis/pilot_v2 --tag qwen15b_pilot_v2 --seed 42 --skip-minicheck --split-mode isolated

# Optional held-out MiniCheck verification (non-truncating per-passage max; reports mc_on_accepted separately)
python score_minicheck_portion.py --tag flan_t5_pilot_v2 --model google/flan-t5-base --n-per-dataset 60 --max-context-tokens 384 --results-dir results/pilot_v2 --analysis-dir analysis/pilot_v2 --split-mode isolated --score-rq2
```

### 3.3 Generate Pilot v2 Plots

```powershell
python plotting.py --tag flan_t5_pilot_v2 --results-dir results/pilot_v2 --analysis-dir analysis/pilot_v2 --plots-dir plots/pilot_v2
python plotting.py --tag qwen15b_pilot_v2 --results-dir results/pilot_v2 --analysis-dir analysis/pilot_v2 --plots-dir plots/pilot_v2
```

### 3.4 Prior v0.2.0 Portion Runs (Preserved Read-Only — Legacy Split Mode)

```powershell
# Note: qwen15b_portion actually ran with --n-per-dataset 6 (not 10) per results/run_meta_qwen15b_portion.json
python run_nested_benchmark.py --model google/flan-t5-base --n-per-dataset 30 --depths 1 2 4 6 --max-context-tokens 512 --skip-minicheck --split-mode legacy --tag flan_t5_portion
python run_nested_benchmark.py --model Qwen/Qwen2.5-1.5B-Instruct --n-per-dataset 6 --depths 1 2 4 --max-context-tokens 320 --skip-minicheck --split-mode legacy --tag qwen15b_portion
```

---

## 4. Output Directory Map

| Directory | Contents | Status |
| :--- | :--- | :--- |
| `results/pilot_v2/` | `nested_raw_*.csv`, `single_topk_*.csv`, `single_uaba_*.csv`, `policies_test_*.csv`, `splits_*.json`, `run_meta_*.json` | **New audited v0.3.0 pilot outputs** |
| `analysis/pilot_v2/` | `dataset_audit.csv`, `policy_summary_*.csv`, `policy_by_dataset_*.csv`, `calibration_ablation_*.csv`, `crc_audit_*.csv`, `cost_frontier_*.csv`, `stability_diagnostics_*.csv`, `rq2_tests_*.json`, `rq2_lockin_audit_*.csv`, `paired_tests_*.csv`, `cross_model_pilot_v2_summary.csv` | **New audited v0.3.0 analysis tables** |
| `plots/pilot_v2/` | `ncd_01_cost_frontier_*`, `ncd_02_calibration_ablation_*`, `ncd_03_stability_regimes_*`, `ncd_04_dataset_heatmap_*`, `ncd_05_crc_risk_coverage_*` (`.png`/`.pdf`) | **New audited v0.3.0 figures** |
| `results/*_portion.*`, `analysis/*_portion.*`, `plots/ncd_*_portion.*` | Prior v0.2.0 portion runs | **Preserved read-only** |
| `analysis/summary_tables.csv`, `plots/01_*`–`10_*` | Original repo commit `0a4ef35` outputs | **Preserved read-only (superseded)** |
| `cache/dc_uaba_cache.sqlite` | Local WAL SQLite cache (embeddings, reranker, generations, NLI, MiniCheck) | **Gitignored (do not redistribute raw passages)** |
