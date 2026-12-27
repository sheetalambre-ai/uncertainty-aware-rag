# Research Report: Audit, Redesign, and Portion Validation of `uncertainty-aware-rag` (NCD-Gate v0.2.0)

> [!IMPORTANT]
> **Evaluation Scope:** Per user instruction, this report presents **fast CPU portion validation** across two openly licensed Apache-2.0 SLMs (`google/flan-t5-base` and `Qwen/Qwen2.5-1.5B-Instruct`) plus verified unit tests (`22/22` passing). **Full-scale GPU evaluation (`n >= 400` per dataset) has not yet been run**, and no publication-level significance claim is made for F1 gains over baselines.

---

## 1. Audit of the Original Prototype

Inspecting the cloned repository (`0a4ef35 Initial commit`) revealed critical methodological, data, licensing, and reporting flaws:

1. **Overstated headline claim:** `README.md` claimed a "statistically significant F1-score improvement (**15.55%** overall) over classical selectors while reducing token consumption." In `analysis/summary_tables.csv`, `0.1554` is the *absolute F1 score*. `TopK` scored `0.1521` with `179.2` tokens; `UABA` scored `0.1554` (+0.0033 F1, `d=0.0105`) while using **+23.3% more tokens** (`220.9`). At matched budget, `UABA-FixedBudget` (`0.1443`, `174` tok) *lost* to `TopK`.
2. **Broken ablations & baselines:** `UABA-NoUtility` only set `eta=0.0` (leaving the utility intact, `p=0.69` vs `UABA`); `DETR` was byte-for-byte identical to `TopK` (`0.15210197`, `179.172` tok); `CAR` collapsed to `1.0` doc (`32.3` tok); `ablation.py` ran only `10` queries (`2` per dataset).
3. **Experimental contamination:** `scratch/merge_results.py` spliced old baseline rows (`mean_entropy=0.2604`) with new `UABA` rows (`mean_entropy=0.8528`), silently overridden by a gitignored `checkpoints/uncertainty_model.pkl` produced by `scratch/train_uncertainty_estimator.py`.
4. **Data & label integrity flaws:** HotpotQA concatenated 10 paragraphs and truncated to `96` words (dropping supporting facts and gold answers); NQ truncated the first 200 document tokens to `96` words; `scholarly-shadows-syndicate/2wikimultihopqa` had unverified provenance/licensing; PopQA yielded no rows in the original run; ASQA evidence was metadata rather than passage text; single-token overlap counted as a retrieval "hit" in `metrics.py`.
5. **Model licensing & config bugs:** `run_cross_model.py` targeted `Qwen/Qwen2.5-3B-Instruct` (**Qwen Research License**, non-commercial — excluded); `config.py` declared `BAAI/bge-reranker-base` while `reranker.py` hardcoded `ms-marco-MiniLM-L-6-v2`.
6. **Engineering bugs:** `generator.py` rewrote the entire JSON cache on every query (`O(n^2)` I/O) and stripped substrings `"assistant"`, `"user"`, `"system"` from normal English words (corrupting `"ecosystem"`, `"abuser"`, `"assistant coach"`); `run_experiment.py` calibrated an abstention threshold on dev then overwrote it with `1.1`.
7. **Invalid significance tests:** `evaluation_pipeline.py` used unpaired Welch `ttest_ind`, and `analysis/statistical_tests.csv` pooled repeated deterministic runs/budgets as independent observations, producing artificially tiny p-values (`1e-131` / `0.0`).

All 7 categories have been fixed in `uncertainty_rag/` and legacy root modules now delegate cleanly to it (both contaminated scratch scripts raise explicit deprecation errors).

---

## 2. Prior-Art Positioning (2024–2026)

| Method / Work | Core Signal | Multi-Depth Iterative? | Cross-Depth Trajectory / Stability? | Abstention / Guarantees | Key Gap Addressed Here |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Adaptive-k** (Taguchi et al., EMNLP 2025, `2025.emnlp-main.1017`) | Largest sorted retrieval score gap (single-pass) | No (1 SLM call) | No | None | Cannot detect when retrieved evidence looks sharp yet fails to support the generated answer (e.g., SQuAD v2 adversarial distractors) |
| **AB-RAG** (Kamthan, June 2026, `arXiv:2606.29090`) | Static single-depth token certainty + evidence consistency + retrieval variance | Yes (iterative loop) | No | Heuristic threshold $\tau$ | Evaluates each depth **independently** — ignores whether the answer stayed stable or flipped as nested evidence expanded; no conformal guarantee |
| **Sufficient Context** (Joren et al., ICLR 2025, `arXiv:2411.06037`) | Post-hoc autorater classifying context sufficiency | No | No | Selective abstention analysis | Requires LLM autorater; does not couple sufficiency to adaptive nested depth control |
| **Axiomatic RAG UQ** (Soudani et al., ACL 2025 Findings, `arXiv:2505.07459`) | Axioms showing standard UE ignores retriever–generator interactions | No | No | Calibration study | Diagnostic framework rather than an online budgeted stopping/abstention policy |
| **NCD-Gate *(this repo)*** | **Causal cross-depth stability** (`stab_exact`, `stab_f1`, `stab_embed_cos`, $\Delta\text{NLL}$, $\Delta\text{ent}$, $\Delta\text{margin}$, $\Delta\text{entail}$, `abstain_flip`) × `(U_ret, U_gen, U_grd)` | Yes (**strictly nested** prefix prompts) | **Yes** (causal trajectory across $k_{t-1}\!\to\!k_t$) | 3-action (**Accept / Early Futility Abstain / Expand**) + **Split Conformal Risk Control (CRC)** | Directly isolates *evidence-locked convergence* vs *parametric lock-in* vs *evidence-driven revision* vs *distractor fragility* under exact cumulative cost accounting |

### Honest Assessment of Novelty
- Adaptive context sizing (`Adaptive-k`), multi-signal iterative stopping (`AB-RAG`), sufficiency checking (`Sufficient Context`), and conformal prediction for RAG are **already active 2025–2026 research areas**.
- **Where genuine novelty can live (once validated at full scale):**
  1. **Truly nested cross-depth trajectory features:** Treating retrieval-depth expansion as a causal sequence where only the trailing passage may be trimmed ensures answer changes between $k_{t-1}$ and $k_t$ reflect *new evidence*, not prompt reshuffling or prefix truncation.
  2. **4-Regime Stability × Grounding Diagnostic:** Empirically separating `Stable + Grounded` from `Stable + Ungrounded` (*parametric lock-in / distractor trap*) — showing why self-consistency/stability **alone** fails in RAG.
  3. **3-Action Budgeted Stopping + Finite-Sample CRC:** Combining early accept, early futility abstention (stopping unanswerable trajectories before wasting deeper calls), and Split Conformal Risk Control evaluated strictly under *cumulative* SLM calls, NLI calls, input tokens, and generated tokens.

---

## 3. Data Integrity & Zero-Leakage Protocol

All datasets and models carry verified permissive licenses (see [DATA_AND_MODEL_LICENSES.md](../DATA_AND_MODEL_LICENSES.md)):
- **Models:** `BAAI/bge-small-en-v1.5` (MIT), `cross-encoder/ms-marco-MiniLM-L-6-v2` (Apache 2.0), `google/flan-t5-base` (Apache 2.0), `Qwen/Qwen2.5-1.5B-Instruct` (Apache 2.0), `MoritzLaurer/deberta-v3-base-mnli-fever-anli` (MIT), `lytang/MiniCheck-DeBERTa-v3-Large` (MIT, **strictly held out** evaluator).
- **Datasets (`analysis/dataset_audit.csv`, full passages `max_words=320`):**

| Dataset | Source | License | `n_examples` (portion / audit) | Mean Passage Words | `answer_in_supporting_rate` | Unanswerables Labeled Supporting |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `squad_v2` | `rajpurkar/squad_v2` (val, 50/50 ans/unans) | CC BY-SA 4.0 | 30 / 100 | 135.4 / 133.1 | **1.000** | **0** |
| `hotpotqa_multihop` | `hotpot_qa` fullwiki (train, 2/2 supporting) | CC BY-SA 4.0 | 30 / 100 | 80.8 / 85.7 | **1.000** | **0** |
| `hotpotqa_fullwiki` | `hotpot_qa` fullwiki (val, 0/1/2 supporting) | CC BY-SA 4.0 | 30 / 100 | 93.5 / 90.4 | *(QA evaluated vs gold; sufficiency tracked separately)* | **0** |
| `boolq` | `google/boolq` (val, 50/50 yes/no) | CC BY-SA 3.0 | 30 / 100 | 101.9 / 100.5 | *(Boolean yes/no)* | **0** |

**Zero leakage:** `split_grouped_dev_cal_test` groups strictly by `group_key` (Wikipedia article title for SQuAD v2, question ID otherwise) and asserts zero overlap across `dev` (30%), `cal` (20%), and `test` (50%). Internal tuning uses `GroupKFold(n_splits=5)` keeping all depths of a question and all paired article questions together.

---

## 4. Empirical Portion Results

### 4.1 Model 1: `google/flan-t5-base` (`n_total=120`, `dev=34 / cal=23 / test=63`, depths `[1,2,4,6]`, `max_ctx=512`)

#### Policy Comparison (Exact Cumulative Cost Accounting)

| Policy | F1 | EM | Gold Recall | MiniCheck *(held-out)* | Coverage | Halluc. | SLM Calls | NLI Calls | Input Tok | Gen Tok | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `UABA-Orig` *(repaired)* | **0.591** | **0.556** | 0.730 | 0.469 | 0.857 | 0.079 | 1.00 | 0.00 | 473.7 | 3.25 | 1647.1 |
| `NCD-Gate` | 0.561 | 0.524 | 0.683 | 0.427 | 0.857 | 0.095 | 1.11 | 1.11 | **257.9** | 3.46 | 1166.5 |
| `NCD-Gate-3Action` | 0.561 | 0.524 | 0.683 | — | 0.857 | 0.095 | 1.11 | 1.11 | 257.9 | 3.46 | 1166.5 |
| `NCD-NoStability` | 0.561 | 0.524 | 0.683 | — | 0.857 | 0.095 | 1.11 | 1.11 | 260.2 | 3.25 | 1156.5 |
| `NCD-NoGrounding` | 0.561 | 0.524 | 0.683 | — | 0.857 | 0.095 | 1.11 | 0.00 | 257.9 | 3.46 | 1166.2 |
| `Adaptive-k` *(EMNLP 2025)* | 0.556 | 0.508 | 0.746 | 0.500 | 0.841 | 0.095 | 1.00 | 0.00 | 323.5 | 2.95 | 1048.9 |
| `AB-RAG` *(arXiv:2606.29090)* | 0.545 | 0.508 | 0.698 | 0.426 | 0.857 | 0.095 | 1.33 | 1.33 | 360.9 | 3.63 | 1392.7 |
| `Fixed-k1` | 0.545 | 0.508 | 0.683 | 0.410 | 0.857 | 0.095 | 1.00 | 0.00 | 201.0 | 2.95 | 1047.0 |
| `NCD-NoRetScore` | 0.545 | 0.508 | 0.683 | — | 0.857 | 0.095 | 1.06 | 1.06 | 231.2 | 3.16 | 1112.6 |
| `NCD-NoTokenConf` | 0.537 | 0.492 | 0.698 | — | 0.857 | 0.095 | 1.86 | 1.86 | 624.9 | 6.10 | 1981.0 |
| `TopK` | 0.534 | 0.492 | 0.746 | **0.519** | 0.857 | 0.095 | 1.00 | 0.00 | 553.7 | 3.14 | 1030.5 |
| `Fixed-k6` | 0.532 | 0.476 | 0.746 | — | 0.841 | 0.095 | 1.00 | 0.00 | 582.5 | 3.02 | 1054.4 |
| `Confidence-Only Gate` | 0.529 | 0.492 | 0.683 | — | 0.857 | 0.095 | 1.06 | 0.00 | 231.3 | 3.02 | 1106.5 |
| `Fixed-k4` | 0.516 | 0.460 | 0.746 | — | 0.857 | 0.095 | 1.00 | 0.00 | 542.5 | 3.06 | 1051.4 |
| `NCD-Gate+CRC(0.20)` | 0.314 | 0.302 | 0.683 | **0.813** *(unans: 1.000)* | 0.286 | **0.000** | 1.11 | 1.11 | 257.9 | 3.46 | 1166.5 |
| `NCD-Gate+CRC(0.15)` | 0.206 | 0.206 | 0.683 | — | 0.127 | **0.000** | 1.11 | 1.11 | 257.9 | 3.46 | 1166.5 |
| `NCD-Gate+CRC(0.10)` | 0.190 | 0.190 | 0.683 | — | 0.111 | **0.000** | 1.11 | 1.11 | 257.9 | 3.46 | 1166.5 |

*Note on `NCD-Gate-3Action`:* Dev-only tuning on `n_dev=34` selected `tau_futile=1.1` (inactive), so it matched `NCD-Gate` identically — left unedited rather than tuned on test.

#### Per-Dataset F1 (`flan_t5_portion`, `test`)

| Policy | `boolq` | `hotpotqa_fullwiki` | `hotpotqa_multihop` | `squad_v2` |
| :--- | :---: | :---: | :---: | :---: |
| `UABA-Orig` *(repaired)* | **0.733** | 0.360 | **0.591** | **0.667** |
| `NCD-Gate` | 0.667 | **0.493** | 0.510 | 0.571 |
| `Adaptive-k` | 0.667 | 0.400 | 0.582 | 0.571 |
| `AB-RAG` | 0.667 | 0.427 | 0.510 | 0.571 |
| `TopK` | 0.533 | 0.400 | 0.574 | 0.611 |
| `Confidence-Only Gate` | 0.600 | 0.427 | 0.510 | 0.571 |

#### Cluster-Paired Significance Tests vs `NCD-Gate` (`n=63` questions, `54` clusters, Holm-Bonferroni)
- **F1 vs all non-CRC baselines:** **NO statistically significant differences** (all `p_wilcoxon_holm = 1.0`, `p_perm_holm = 1.0`). Raw deltas: `+0.019` vs `AB-RAG`, `+0.006` vs `Adaptive-k`, `+0.037` vs `Confidence-Only`, `+0.038` vs `TopK`, `-0.017` vs `UABA-Orig`.
- **Cumulative Input Tokens (statistically significant reductions):**
  - vs `TopK`: **−316.1** tokens (`CI [-373.0, -240.0]`, `p_wilcox_holm < 0.0001`, `p_perm_holm = 0.0034`, `d_z = -1.22`)
  - vs `UABA-Orig`: **−238.7** tokens (`CI [-293.8, -166.3]`, `p_wilcox_holm < 0.0001`, `p_perm_holm = 0.0034`, `d_z = -0.96`)
  - vs `Fixed-k6`: **−342.8** tokens (`p_wilcox_holm < 0.0001`, `d_z = -1.37`)
  - vs `Fixed-k4`: **−296.0** tokens (`p_wilcox_holm < 0.0001`, `d_z = -1.22`)
  - vs `Fixed-k2`: **−103.6** tokens (`p_wilcox_holm < 0.0001`, `d_z = -0.43`)
  - vs `Adaptive-k`: **−98.9** tokens (`CI [-165.8, -28.7]`, `p_wilcox_holm = 0.0146`, `p_perm_holm = 0.0638`, `d_z = -0.37`)
  - vs `NCD-NoTokenConf`: **−296.8** tokens (`p_wilcox_holm = 0.0086`, `p_perm_holm = 0.0034`, `d_z = -0.53`)
  - vs `AB-RAG`: **−120.2** tokens (`CI [-243.4, -19.6]`, `p_wilcox_holm = 0.464` after Holm adjustment)

#### Calibration & Risk–Coverage (`dev → test`)

| Model | Subset | AUROC | AUPRC | ECE | Adaptive-ECE | Brier | AURC | E-AURC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Confidence-Only (exp(-NLL))` | all_depths | **0.7068** | 0.6345 | 0.2994 | 0.2817 | 0.3082 | **0.3130** | **0.1822** |
| `AB-RAG` | all_depths | 0.6418 | 0.6162 | 0.2425 | 0.2010 | 0.2789 | 0.3973 | 0.2664 |
| `NCD-Gate` | all_depths | 0.6813 | 0.6726 | 0.2083 | 0.1874 | 0.2689 | 0.3656 | 0.2348 |
| `NCD-NoStability` | all_depths | 0.6848 | 0.6303 | 0.2409 | 0.2515 | 0.2789 | 0.3375 | 0.2067 |
| `NCD-NoTokenConf` | all_depths | 0.6425 | 0.6281 | 0.2004 | 0.1944 | 0.2683 | 0.4135 | 0.2826 |
| `NCD-NoGrounding` | all_depths | 0.6655 | 0.6409 | 0.2165 | 0.2085 | 0.2695 | 0.3514 | 0.2206 |
| `NCD-NoRetScore` | all_depths | 0.6654 | **0.7066** | **0.1764** | **0.1641** | **0.2501** | 0.4199 | 0.2890 |
| `NCD-Gate` | `depth_gt1` | 0.7138 | 0.6972 | 0.2052 | — | 0.2568 | 0.3417 | 0.2131 |
| `NCD-NoStability` | `depth_gt1` | 0.7107 | 0.6540 | 0.2235 | — | 0.2672 | 0.3168 | 0.1881 |

#### 4-Regime Cross-Depth Stability × Grounding Diagnostic (`flan_t5_portion`, `test`, `depth_idx >= 1`)

| Regime | Count | Mean F1 | Error Rate | Unanswerable Rate | Hallucination Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Stable + Grounded** *(Evidence-Locked Convergence)* | 101 | **0.689** | **29.7%** | 11.9% | 11.9% |
| **Flipped + Grounded** *(Evidence-Driven Revision)* | 10 | 0.498 | 50.0% | 0.0% | 0.0% |
| **Stable + Ungrounded** *(Parametric Lock-In)* | 61 | 0.375 | 62.3% | **21.3%** | 8.2% |
| **Flipped + Ungrounded** *(Distractor Fragility)* | 17 | 0.182 | **82.4%** | 11.8% | 5.9% |

---

### 4.2 Model 2: `Qwen/Qwen2.5-1.5B-Instruct` (`n_total=24`, `dev=8 / cal=4 / test=12`, depths `[1,2,4]`, `max_ctx=320`)

> **Pilot caveat:** Due to CPU float32 inference cost (`~8–9s/output`), this cross-model run uses `n_total=24` (`n_test=12`). Treat all metrics below strictly as **directional pilot verification** that the pipeline transfers to a causal instruction-tuned SLM family.

- **Policy highlights:** `NCD-Gate` achieved `F1=0.753` (`218.3` in_tok, `1.0` call), tying `Fixed-k1` and `AB-RAG` while outperforming `TopK` (`0.650`, `405.9` in_tok), `UABA-Orig` (`0.650`, `419.8` in_tok), and `Adaptive-k` (`0.503`, `322.1` in_tok). `NCD-NoRetScore` hit `0.836` (`383.8` in_tok). On `n_cal=4`, Split CRC properly abstained on all items (`coverage=0.000`) because the exact finite-sample bound `(0+1)/(4+1)=0.20` cannot certify risk `< 0.20` with 4 calibration points.
- **Calibration & Risk–Coverage (`dev → test`):**
  - **All depths:** `NCD-Gate` (`AUROC=0.7273`, `AUPRC=0.7073`, `AURC=0.2123`) vs `NCD-NoStability` (`0.6109`, `0.4769`, `0.2732`), `AB-RAG` (`0.4909`, `0.4444`, `0.3304`), `Confidence-Only` (`0.4364`, `0.2930`, `0.2981` — RLHF overconfidence!).
  - **`depth_gt1` (stability active):** `NCD-Gate` (`AUROC=0.8203`, `AUPRC=0.7933`, `AURC=0.1505`) vs `NCD-NoStability` (`0.7031`, `0.5224`, `0.1856`), `AB-RAG` (`0.5000`, `0.5063`, `0.2922`), `Confidence-Only` (`0.4375`, `0.4111`, `0.3614`).
- **4-Regime Diagnostic (`qwen15b_portion`, `test`, `depth_idx >= 1`):**
  - `Stable + Grounded` (`n=11`): **F1=`0.782`**, error=`18.2%`, unanswerable=`0.0%`
  - `Stable + Ungrounded` (`n=8`): F1=`0.625`, error=`37.5%`, unanswerable=`37.5%`
  - `Flipped + Ungrounded` (`n=2`): F1=`0.500`, error=`50.0%`, unanswerable=`50.0%`
  - `Flipped + Grounded` (`n=3`): F1=`0.333`, error=`66.7%`, unanswerable=`0.0%`

Full side-by-side table saved at `analysis/cross_model_portion_summary.csv`.

---

## 5. Honest Assessment: Contribution, Limitations, & Publication Potential

### What the Portion Evidence *Actually* Supports
1. **The audit & benchmark infrastructure are genuinely solid:** 100% answer-in-supporting integrity, zero unanswerable label corruption, strict prefix nesting, zero-leakage grouped splits, exact cumulative cost accounting, verified MIT/Apache-2.0/CC BY-SA provenance, and `22/22` passing invariant tests.
2. **The 4-Regime Cross-Depth Stability × Grounding Diagnostic is the strongest, clearest finding:** On *both* model families, `Stable + Grounded` drastically outperforms `Stable + Ungrounded` (error rate `29.7%` vs `62.3%` on Flan-T5; `18.2%` vs `37.5%` on Qwen2.5-1.5B), demonstrating empirically why answer stability alone is vulnerable to parametric lock-in on unanswerable/distractor queries.
3. **Statistically significant cumulative token savings:** On `flan_t5_portion`, `NCD-Gate` cuts cumulative input tokens by **45.6%** vs repaired `UABA-Orig`, **53.4%** vs `TopK`, and **20.3%** vs `Adaptive-k` (Holm-adjusted cluster-paired Wilcoxon significant) without degrading F1.
4. **Pilot error-detection gains on instruction-tuned Qwen2.5-1.5B:** White-box confidence alone (`exp(-NLL)`) degraded below random (`AUROC=0.436`), whereas adding cross-depth stability raised `AUROC` from `0.611` (`NCD-NoStability`) to `0.727` (`0.820` at `depth_gt1`).

### What Is *Not Yet Proven* (Limitations)
1. **No statistically significant F1 gain over baselines:** At `n_test=63` (Flan-T5) and `n_test=12` (Qwen), `NCD-Gate` does *not* significantly beat `UABA-Orig` (which achieved the highest raw F1 `0.591` on Flan-T5 after our bug fix), `Adaptive-k`, or `AB-RAG`.
2. **Conservative small-sample dev tuning:** With `n_dev=34` (Flan-T5) and `n_dev=8` (Qwen), `GroupKFold` chose conservative early-stopping thresholds (`1.11` and `1.00` SLM calls) and disabled `NCD-Gate-3Action`'s futility threshold (`1.1`). Consequently, `NCD-Gate` tied `NCD-NoStability` in policy F1 on Flan-T5 despite stronger `AUPRC`/`ECE`.
3. **Very conservative CRC coverage:** Split CRC achieved **0.0% hallucination**, but coverage was only `11–29%` at `n_cal=23` and `0%` at `n_cal=4` due to the exact $(n+1)^{-1}$ finite-sample term. Practical deployment needs `n_cal >= 150–300`.
4. **MiniCheck grounding trade-off on short contexts:** On `flan_t5_portion`, `NCD-Gate`'s raw `MiniCheck` (`0.427`) trails `TopK` (`0.519`) and `Adaptive-k` (`0.500`), reflecting that shorter `k=1` contexts supply fewer supporting spans for multi-hop claims (CRC pushes it to `0.813`).
5. **CPU latency overhead of NLI:** Running DeBERTa-v3 NLI adds `~50–100 ms/output` on CPU (fast relative to Qwen's `~8s`, non-trivial relative to Flan-T5's `~0.5s`).

### Publication Potential & Concrete Roadmap
- **Today (portion scale):** **Not yet publishable** as a main-conference empirical paper — `n_test=63` / `12` is too small to establish policy-level F1 superiority or prove `NCD-Gate-3Action` / `NCD-Gate` beats `AB-RAG` and `UABA-Orig` at matched cost.
- **Potential after full-scale GPU run:** **Strong workshop / findings / short-paper potential (and competitive full paper if F1/risk-coverage gains hold at scale)** if centered honestly around:
  1. **Large-scale nested evaluation** (`n >= 400` per dataset: `dev=120`, `cal=150`, `test=200+`) across **3 model families** (`Flan-T5-base`, `Qwen2.5-1.5B-Instruct`, `SmolLM2-1.7B-Instruct` — all already cached and Apache 2.0!).
  2. **Matched-cost Pareto curves** sweeping `cost_penalty` across `Adaptive-k`, `AB-RAG`, `Confidence-Only`, repaired `UABA-Orig`, `NCD-Gate`, and `NCD-Gate-3Action` (plotting F1, MiniCheck, and Hallucination Rate against exact total FLOPs / input tokens / wall-clock latency).
  3. **Controlled retrieval-corruption stress tests** (`0%`, `50%`, `100%` supporting-passage drop) to directly evaluate early futility abstention and unanswerable CRC coverage at `n_cal >= 150`.
  4. **Additional domain/long-form dataset** (e.g., `QASPER`, CC BY 4.0) to test transfer beyond Wikipedia QA.
