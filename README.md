# NCD-Gate (`uncertainty-aware-rag` v0.3.0)

> [!NOTE]
> **Current study: v4 (December 2026).** It replaces the v0.2-v0.3.1 evidence below, whose main test was confounded ([AUDIT_V4.md](AUDIT_V4.md)).
> Finding: answer agreement over nested retrieval depths detects errors better than random subsets or reordering at equal generation
> count on both models, and better than three samples on one. One extra call on the top passage matches the full three-depth signal
> within +/-0.03 AUROC on unused questions. The signal did not improve adaptive stopping.
> Limits: with weaker retrieval the advantage over random subsets halves and is significant on flan-t5 only. Whether the signal adds to ten samples is not
> established. Intervals were corrected on 2026-12-27 ([STATS_VALIDATION_REPORT.md](STATS_VALIDATION_REPORT.md)). Project status: [PROJECT_AUDIT.md](PROJECT_AUDIT.md). Reproduce with [REPRODUCE_V4.md](REPRODUCE_V4.md).
> Paper: [paper/v4/main.tex](paper/v4/main.tex). Plans: [V4](experiments/V4_PROTOCOL.md), [V4b](experiments/V4B_CONFIRM_PROTOCOL.md), [V4c](experiments/V4C_PROTOCOL.md).
> Next steps: [ROADMAP_V4.md](ROADMAP_V4.md).

> [!IMPORTANT]
> **Status: Audited, tested (`30` unit/regression tests), leakage-free pilot v2 complete across 2 Apache-2.0 SLMs.**
> Full-scale GPU evaluation (`n >= 800`/dataset, uncontaminated evaluation splits, open-domain retrieval, 3rd model `SmolLM2-1.7B-Instruct`) is intentionally deferred — see [FULL_SCALE_ROADMAP.md](FULL_SCALE_ROADMAP.md).
> **Do not cite the original prototype's headline "15.55% F1 improvement" claim** — see [RESEARCH_AUDIT.md](RESEARCH_AUDIT.md) and [PILOT_RESULTS.md](PILOT_RESULTS.md).

This repository audits, repairs, and extends `uncertainty-aware-rag` into **NCD-Gate** (**N**ested **C**ross-**D**epth Stability × Grounding Gate), a reproducible, zero-leakage testbed comparing adaptive retrieval, RAG uncertainty estimators, and conformal abstention methods from 2024–2026 literature.

---

## 1. Documentation Index

| Document | Contents |
| :--- | :--- |
| **[RESEARCH_AUDIT.md](RESEARCH_AUDIT.md)** | Full audit (original `0a4ef35`, v0.2.0, v0.3.0), ethical & licensing audit, verified 2024–2026 prior-art table, genuine research gap, and formal mathematical hypotheses (**H1–H3**) |
| **[PILOT_RESULTS.md](PILOT_RESULTS.md)** | Complete **Pilot v2** results (`flan-t5-base` `n_test=120`, `Qwen2.5-1.5B-Instruct` `n_test=24`), cluster-bootstrap 95% CIs, Holm-adjusted paired tests, CRC audit, RQ1–RQ5 answers, and negative findings |
| **[FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md)** | Quantitative 5-category failure-case breakdown, verbatim examples (`"Cobham-Edmonds"` cross-model adversarial FP, NLI FN), interaction-feature ablation leak fix, and **Go / No-Go Verdict** |
| **[REPRODUCIBILITY.md](REPRODUCIBILITY.md)** | Exact offline environment, frozen configs, split manifests, SQLite cache schema, CLI commands, and output directory map |
| **[EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)** | Chronological timestamped audit/experiment log with durations, failures, cancellations, and decisions |
| **[FULL_SCALE_ROADMAP.md](FULL_SCALE_ROADMAP.md)** | GPU-ready plan, contamination fixes, open-domain pools, statistical power calculations, and publication criteria |
| **[DATA_AND_MODEL_LICENSES.md](DATA_AND_MODEL_LICENSES.md)** | Verified MIT / Apache-2.0 models and CC BY-SA 3.0/4.0 datasets (plus excluded assets) |

---

## 2. What Was Completed vs. Deferred

- **Completed (v0.3.0):**
  - Split-first **zero-leakage** dataset loading (`load_and_split_benchmark_corpus` + `validate_zero_split_leakage` verifying `0` ID, group, supporting-passage, and distractor overlap across splits).
  - Strictly nested prefix prompt construction (`uncertainty_rag/nested.py`) — `0` prompts `>512` tokens on `flan_t5_pilot_v2`.
  - Fixed `UABA-Orig` / `CAR` budget-cap bug (`max(cfg.max_budget, base_budget)`).
  - Realistic uncached latency tracking inside SQLite cache for `NLIGrounder` and `CrossEncoderReranker`.
  - Dev-only `GroupKFold` Brier-score `C` tuning + Split **Cluster-CRC** & explicit marginal-vs-conditional audit.
  - Scientifically faithful 2025–2026 baselines: `Adaptive-k` (Taguchi et al., EMNLP 2025), **training-free `AB-RAG-TF`** (Kamthan, 2026), `AB-RAG (Learned)`, `Sufficient-Context-Gate` (Joren et al., ICLR 2025 proxy), `Axiomatic-UE Gate` (Soudani et al., ACL 2025 Findings proxy).
  - Ethical metrics: `minicheck_accepted_only` (prevents abstention-inflated grounding), `unsupported_answer` (tracks ungrounded errors on answerables), and dual `f1_context_faithful` (addresses `hotpotqa_fullwiki` `0`-supporting label conflict).
  - **`30` unit & regression tests** under `tests/`.
- **Pilot Evidence (Not Full-Scale Publication Proof):**
  - `flan_t5_pilot_v2` (`n_test=120`): `NCD-Gate` tied #1 F1 (`0.617`) with significant token & uncached-latency reductions vs `AB-RAG-TF` (`0.612`, `−333` tok, `−4.87s`) and `Sufficient-Context-Gate` (`0.617`, `−190` tok, `−2.47s`), and beat training-free `AB-RAG-TF`/`Axiomatic-UE` on AUROC (`0.667` vs `0.585`/`0.583`, 95% CIs exclude 0). **No significant F1 gain** (`p_holm=1.0`).
  - `qwen15b_pilot_v2` (`n_test=24`): **Negative policy-F1 result** (`Confidence-Only` / `AB-RAG-TF` `0.575` vs `NCD-Gate` `0.533`, 1-question diff), while `Confidence-Only` AUROC collapsed (`0.473`) vs `NCD-Gate` (`0.836`, CI excludes 0) and removing grounding hurt significantly (`−0.157`).
  - **RQ2 confound caught:** Raw `Stable + Ungrounded` is heavily confounded by `"unknown"` abstentions (`88.9%` on Qwen!) and NLI false negatives; non-abstaining Fisher tests are **not significant** (`p=0.248` Flan-T5, `p=0.231` Qwen).
- **Deferred to GPU:** Replacing `hotpotqa_multihop` (`train` split) to eliminate Flan/pretraining contamination, open-domain retrieval pools (`N≥1000`), `n_test ≥ 1,100` & `n_cal ≥ 200` clusters, `SmolLM2-1.7B-Instruct` full run, `SeaKR` / `AdaCAD`, non-DeBERTa verifier + human audit, and retrieval-corruption sweeps.

---

## 3. Quick Start (Offline-Safe)

```powershell
$env:TRANSFORMERS_OFFLINE='1'; $env:HF_HUB_OFFLINE='1'; $env:HF_DATASETS_OFFLINE='1'

# 1. Run all 30 unit & regression tests
python -m pytest -v

# 2. Re-evaluate Pilot A from saved CSVs (~5 min incl. frontier sweep & bootstrap CIs)
python run_nested_benchmark.py --model google/flan-t5-base --n-per-dataset 60 --depths 1 2 4 6 --max-context-tokens 384 --output-dir results/pilot_v2 --analysis-dir analysis/pilot_v2 --tag flan_t5_pilot_v2 --seed 42 --split-mode isolated --re-eval-only

# 3. Prior v0.2.0 Qwen portion command (corrected: actual run used n_per_dataset=6)
# python run_nested_benchmark.py --model Qwen/Qwen2.5-1.5B-Instruct --n-per-dataset 6 --depths 1 2 4 --max-context-tokens 320 --skip-minicheck --split-mode legacy --tag qwen15b_portion
```

Full commands for every pilot run and plot are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

---

## 4. License Notice

- **Source code:** MIT License ([LICENSE](LICENSE)).
- **Derived dataset artifacts** (`results/**/*.csv` containing verbatim questions/answers from `squad_v2`, `hotpot_qa`, `boolq`): subject to **CC BY-SA 4.0 / 3.0** attribution and ShareAlike terms (see [DATA_AND_MODEL_LICENSES.md](DATA_AND_MODEL_LICENSES.md)). Local `cache/dc_uaba_cache.sqlite` is gitignored and must not be redistributed.
