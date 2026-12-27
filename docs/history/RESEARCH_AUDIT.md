# Research, Ethical, and Methodology Audit — `uncertainty-aware-rag` / NCD-Gate

**Date:** `2026-12-20`  
**Base commit:** `0a4ef35` (original prototype preserved untouched in git history; v0.2.0 `*_portion` artifacts preserved untouched on disk)  
**Current codebase:** v0.3.0 audited pilot (`uncertainty_rag/` + `results/pilot_v2/` + `analysis/pilot_v2/`)

---

## 1. Repository Health & Audit Summary

We audited three layers of the project: (a) the original cloned prototype (`0a4ef35`), (b) our initial v0.2.0 refactor (`*_portion` runs), and (c) the v0.3.0 audited pilot (`pilot_v2`).

### 1.1 Issues Fixed from the Original Prototype (`0a4ef35` → v0.2.0)

| # | Category | Finding in `0a4ef35` | Resolution |
| :-: | :--- | :--- | :--- |
| 1 | Overstated Headline | `README.md` reported `0.1555` (absolute F1) as a "15.55% improvement" over TopK (`0.1521`) while consuming +23.3% more tokens; fixed-budget UABA (`0.1443`) lost to TopK | Replaced with paired absolute & delta reporting under matched generator, questions, and budgets |
| 2 | Data Integrity | HotpotQA concatenated 10 paragraphs and truncated to 96 words (dropping ~80% of gold answers); PopQA returned 0 rows; ASQA stored metadata instead of passage text; single-token overlap counted as retrieval "hit" | Replaced with full-passage (`max_words=320`) loaders for 4 verified CC BY-SA datasets (`100%` answer-in-supporting on `squad_v2` & `hotpotqa_multihop`), explicit `is_supporting` flag, and provenance-based Recall/MRR/NDCG |
| 3 | Contamination | Gitignored `checkpoints/uncertainty_model.pkl` silently overrode UABA's entropy; `scratch/merge_results.py` spliced mismatched entropy scales (`0.26` vs `0.85`) | Disabled both scratch scripts (`RuntimeError`); all models fit strictly inside `GroupKFold` on `dev` |
| 4 | Broken Baselines | `DETR == TopK` byte-for-byte; `CAR` collapsed to 1 doc; `UABA-NoUtility` only set `eta=0` | Reimplemented all selectors cleanly with verified invariants (`tests/test_selectors_and_submodularity.py`) |
| 5 | Invalid Stats | `evaluation_pipeline.py` ran unpaired Welch t-tests treating repeated deterministic seeds as independent (`p ~ 1e-131`) | Replaced with cluster-resampled paired bootstrap 95% CIs, paired Wilcoxon/permutation, and Holm-Bonferroni correction |
| 6 | Licensing | Included `Qwen/Qwen2.5-3B-Instruct` (non-commercial Qwen Research License) and unverified `scholarly-shadows-syndicate/2wikimultihopqa` mirror | Excluded both; restricted strictly to MIT / Apache-2.0 models and CC BY-SA 3.0/4.0 datasets ([DATA_AND_MODEL_LICENSES.md](../DATA_AND_MODEL_LICENSES.md)) |
| 7 | Engineering Bugs | `O(n^2)` JSON cache rewrite; `clean_generation` stripped `"assistant"`, `"user"`, `"system"` inside English words; reranker config mismatch | Atomic WAL SQLite cache; regex-safe `clean_generation`; config-aligned `ms-marco-MiniLM-L-6-v2` |

### 1.2 Critical Issues Found in Our Own v0.2.0 Code (`*_portion` → v0.3.0 `pilot_v2`)

Auditing v0.2.0 directly before trusting any pilot numbers uncovered **8 additional methodological, fairness, and ethical issues**:

| # | Severity | Finding in v0.2.0 | Exact Quantitative Evidence | Fix Implemented in v0.3.0 |
| :-: | :---: | :--- | :--- | :--- |
| 1 | **High** | **Cross-split hard-negative passage leakage** in `load_squad_v2_all` / `load_boolq_all` (global negative pool built before splitting) | `squad_v2`: `1` `dev` supporting passage in `test` negs, `20` shared distractors; `boolq`: `1` `test` supporting passage in `cal` negs, `23` shared distractors | Added split-first `load_and_split_benchmark_corpus` + `validate_zero_split_leakage` asserting **0** overlap across IDs, groups, supporting passages, and `squad_v2`/`boolq` distractors (`pilot_v2`: **all 0s verified**) |
| 2 | **High** | **Unbalanced `hotpotqa_fullwiki` strata across splits** | `flan_t5_portion`: `test` had `7/5/3` (`0/1/2` supporting) vs `cal` `1/2/3` | Stratified `split_grouped_dev_cal_test` by `(dataset, primary_stratum)` while keeping `group_key` atomic |
| 3 | **High** | **`UABA-Orig` budget cap bug** (`min(int(base_budget * mult), cfg.max_budget)` where `cfg.max_budget=448 < base_budget=512`) | `flan_t5_portion`: `TopK` mean `553.7` input tokens vs `UABA-Orig` `473.7` | Fixed `select_uaba_orig`, `select_car`, and `DC-UABA-MonotonicBudget` to use `max(cfg.max_budget, base_budget)`; added top-1 trim fallback in `select_topk` |
| 4 | **High** | **Silent >512 input-token overflow on `flan-t5-base`** | `flan_t5_portion`: `220` nested prompts and `56` `TopK` prompts exceeded `512` tokens (max `622`) | Ran `flan_t5_pilot_v2` with `max_context_tokens=384` → **`0` nested and `0` TopK prompts `>512`** (max `498`). Note: `UABA-Orig` intentionally expanded past `384` on `10/120` test items (max `560`) |
| 5 | **High** | **Cache-distorted latency reporting** (SQLite cache hits recorded lookup time instead of model compute time) | `flan_t5_portion`: `nli_latency_ms = 0.308 ms`, `retrieval_latency_ms = 14.4 ms` | Cached per-pair uncached `latency_ms` in `NLIGrounder` & `CrossEncoderReranker` with one-time probe backfill. `flan_t5_pilot_v2` now reports realistic `nli_latency_ms = 2504.7 ms`, `retrieval_latency_ms = 2070.1 ms` |
| 6 | **High** | **Regularization overfitting (`p ≈ n`)** with hardcoded `C=0.5` | `n_dev=34` (Flan-T5) / `8` (Qwen) with `29–39` features produced `0.001/0.999` extreme risks and poor CRC conditional risk (`0.45–0.50`) | Added dev-only `GroupKFold` Brier-score `C` tuning over `(0.01, 0.05, 0.1, 0.5, 1.0)` identically for every learned model; `NCD-Gate` ECE improved `0.208 → 0.072` and CRC conditional risk dropped `0.45 → 0.27–0.35` |
| 7 | **Medium** | **CRC exchangeability & schema gaps** (question-level only; missing `action_taken`/`futile_abstained` on single-pass policies) | SQuAD v2 clusters multiple questions per Wikipedia article | Added `conformal_risk_control_cluster_threshold`, `audit_crc_evaluation` (`crc_audit_*.csv`), explicit `cal_sufficient` flag, and uniform non-NaN policy schema |
| 8 | **Medium** | **`README.md` reproducibility typo** | Listed `--n-per-dataset 10` for `qwen15b_portion` when `run_meta_qwen15b_portion.json` actually ran `n_per_dataset=6` | Corrected in updated `README.md` and `REPRODUCIBILITY.md` |

---

## 1.3 Second-Pass Forensic Audit (v0.3.0 → v0.3.1, `2026-12-24`)

An independent adversarial audit of `uncertainty_rag/`, `aggregate_multiseed.py`, `run_corruption_pilot.py`, `cache/dc_uaba_cache.sqlite`, and all saved CSVs confirmed **zero fabricated predictions, zero hidden pickles (`checkpoints/` absent), zero test-set label tuning, and zero within-seed split leakage**, while catching **7 additional concrete flaws** explaining the observed empirical results:

| # | Severity | Finding in v0.3.0 | Exact Quantitative Evidence | Resolution / Status |
| :-: | :---: | :--- | :--- | :--- |
| 1 | **High** | **Cross-seed cluster pseudo-replication** in `aggregate_multiseed.py` (`ucluster = t + "::" + group_key`) | Pooled 3-seed `flan-t5-base` test set has `180` unique IDs and **`159` unique groups** (NOT `166`): `s42` vs `s123` share `2` test groups (`1` `s42.test` ID in `s123.cal`), `s42` vs `s2026` share `4` test groups, `s123` vs `s2026` share `1` test group (`1` `s123.test` ID in `s2026.cal`). | **Fixed** (`ucluster = group_key`); re-ran `aggregate_multiseed.py`, saved `analysis/multiseed/multiseed_integrity_audit.json`. |
| 2 | **High** | **Unfair budget & truncation advantage for `UABA-Orig`** | `UABA-Orig` used `max_b = max(448, 384) = 448` ctx tokens (no trimming), exceeding `384` on **`18–24/60`** test queries and `512` input tokens on **`3–7/60`** (`10/120` in `pilot_v2`). Meanwhile `Fixed-k6` trimmed the trailing passage on **`55–59/60`** queries! On `flan_t5_s2026` `hotpotqa_multihop`, `5/6` `UABA-Orig` wins occurred where `Fixed-k6` trimmed the context. | Documented prominently; `multiseed_integrity_audit.json` now audits budgets & truncation per run. |
| 3 | **High** | **Process-salted `hash(ctx)` non-determinism** in `data_pipeline.py` | Python's runtime `PYTHONHASHSEED` assignment has no effect on `hash()`. `sorted(pool_map.keys())` shuffled differently per process, causing `ctx_tok_mismatch=19`, `pred_mismatch=4` (`s42` vs `pilot_v2`), and `9/144` `gen_nll` diffs up to `0.0419` (`qwen15b_s42` vs `qwen15b_pilot_v2`). | **Fixed** via deterministic SHA-1 `_stable_ctx_key(title, ctx)` + regression test `test_stable_ctx_key_is_process_deterministic`. |
| 4 | **High** | **Double-counted rows across directories** | Total verified rows across `pilot_v2` + `multiseed` = `3,384`, but **unique** `(model, policy_type, id, depth_k)` = **`2,628`** (`qwen15b_s42` duplicates `qwen15b_pilot_v2`; `flan_t5_s42` overlaps `flan_t5_pilot_v2` on `120` IDs / `44` test IDs, with `160` split mismatches). | Explicitly reported everywhere; never pooled across directories. |
| 5 | **High** | **Small-sample label shift & LR sign inversion** | At `n_dev=36`, `s42` `dev` error rate was `0.535` (`hotpotqa_multihop`: `0.833`) vs `test` `0.371` (`0.233`), and `dev42` had higher `ret_top1_prob` on errors (`0.896` vs `0.751`). All 3 LR heads learned positive `ret_top1_prob` weights (`+0.093` to `+0.168`), causing inversion on corruption (`0.267–0.332`; even wider `C=1e-4` only reached `0.428`). On `s123`, `dev` OOF AUROC inverted (`0.207–0.378`) and all learned models collapsed to `Fixed-k1` (`slm_calls=1.000`). | Diagnosed quantitatively; contrasts sharply with training-free `ret_entropy` alone (`0.846` Qwen, `0.960` corruption!) and `AB-RAG-TF` (`0.930` corruption). |
| 6 | **Medium** | **Contradictory abstention encoding in grounding features** | `lexical_span_grounding` returns **`1.0`** on abstentions (inverting `span_grounding` AUROC to **`0.664` on Qwen** and `0.603` on `flan_t5_s2026`), whereas `NLIGrounder` returns **`0.0`** on abstentions (penalizing correct unanswerable abstentions in `AB-RAG-TF`; setting `r_ev=0.5` when abstained improved `AB-RAG-TF` by **`+0.004` to `+0.013`** on all 4 Flan-T5 splits). | Documented in `grounding.py` and manuscript; preserved raw CSV semantics untouched for reproducibility. |
| 7 | **Medium** | **Legacy SQLite cache entries lacking `latency_ms`** | `1,134/3,531` NLI and `5,307/9,486` rerank cache rows lacked stored `latency_ms`, triggering CPU-load-sensitive fallback probes (`s42` ret `8,745 ms` vs `s2026` `1,973 ms`, `4.4×` drift). | Disclosed in audit and manuscript; full-scale GPU runs should start with a clean timing-populated cache. |
| 8 | **High** | **`sharey=True` plot mislabeling bug in `aggregate_multiseed.py`** | In `ms_02_calibration_ablations_3models.{pdf,png}`, `sharey=True` caused the right subplot (`Qwen2.5-1.5B-Instruct`) to overwrite the left subplot's (`flan-t5-base`) y-axis labels with Qwen's sort order (e.g., labeling `NCD-Gate`'s red bar `Axiomatic-UE`). Caught via visual PDF page inspection! | **Fixed** (`sharey=False` + greedy label stagger on `ms_01`); regenerated both PNG/PDF plots and copied to `paper/figures/`. |

---

## 2. Ethical, Licensing, and Safety Audit (Unresolved & Mitigated Risks)

1. **Benchmark / pretraining contamination in `hotpotqa_multihop` (`train` split) — UNRESOLVED (documented for full-scale fix):**
   - `load_hotpotqa_multihop_all` reads from `hotpot_qa ("fullwiki", split="train")`. `google/flan-t5-base` was instruction-tuned on the Flan collection (which includes HotpotQA `train`), and modern causal SLMs have broad QA exposure.
   - **Impact:** Inflates apparent RAG accuracy and confounds memorized answers with context reading.
   - **Mitigation in v0.3.0:** Disclosed prominently across all reports; **full-scale evaluation must replace HotpotQA `train` with uncontaminated held-out/post-cutoff/BEIR datasets** (see [FULL_SCALE_ROADMAP.md](FULL_SCALE_ROADMAP.md)).
2. **Prompt-vs-metric contradiction on `hotpotqa_fullwiki` (`num_supporting_present == 0`) — MITIGATED via dual scoring:**
   - The prompt instructs the SLM: *"If the context does not contain enough information to answer, respond with: unknown."* Yet standard `is_answerable=True` scores `"unknown"` as `F1=0.0` and parametric guessing as `F1=1.0`.
   - **Fix in v0.3.0:** Preserved standard `f1` untouched AND added transparent dual column `f1_context_faithful` (rewarding `"unknown"` = `1.0` and penalizing guessing = `0.0` strictly when `num_supporting_present == 0` on `hotpotqa_fullwiki`).
3. **Misleading abstention-inflated grounding & missing answerable hallucinations — MITIGATED:**
   - Previously, `hallucinated` only counted non-abstentions on unanswerable SQuAD v2 items, and CRC forced abstentions set `minicheck_support=1.0` (making `NCD-Gate+CRC(0.20)` look like `0.813` MiniCheck despite refusing `71.4%` of queries!).
   - **Fix in v0.3.0:** Added `minicheck_accepted_only` (`NaN` whenever `final_abstained==1`) and `unsupported_answer` (`(final_abstained==0) & (f1<0.5) & (nli_max_entail<0.5)`).
4. **Evaluator partial correlation — UNRESOLVED (documented):**
   - `NLIGrounder` (`MoritzLaurer/deberta-v3-base-mnli-fever-anli`) and `MiniCheckEvaluator` (`lytang/MiniCheck-DeBERTa-v3-Large`, Tang et al., EMNLP 2024) are distinct checkpoints but share the DeBERTa-v3 architecture family and the same hypothesis template (`"The answer to the question '{q}' is {pred}."`). Treat MiniCheck as *partially independent*, not fully orthogonal.
5. **ShareAlike (`CC BY-SA`) vs `MIT` license boundary — DOCUMENTED:**
   - Code is `MIT`. Datasets (`squad_v2`, `hotpot_qa` CC BY-SA 4.0; `boolq` CC BY-SA 3.0) require attribution and ShareAlike compliance. Derived CSVs under `results/` containing verbatim dataset questions/answers remain subject to ShareAlike; `cache/dc_uaba_cache.sqlite` must remain gitignored.
6. **Closed-pool retrieval (10–12 passages) — UNRESOLVED (roadmap):**
   - Real open-domain RAG operates over thousands/millions of passages. Score variance, retrieval entropy, and `Adaptive-k` gap statistics behave differently at `N=10–12` vs `N≥1000`.

---

## 3. Verified 2024–2026 Prior-Art Comparison

All citations below were verified via live search on `2026-12-20`:

| Work (Verified Venue / ID) | Core Signal | Adaptive Depth? | Cross-Depth Trajectory? | Training-Free? | Key Limitation / Baseline Fidelity in Repo |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **DRAGIN** (ACL 2024) | Token entropy + attention-based info-need detection (RIND) + QFS | Dynamic mid-gen | No | Yes | Triggers retrieval mid-generation on open-pool docs; not evaluated in fixed-context nested loop |
| **MiniCheck** (Tang et al., EMNLP 2024, `arXiv:2404.10774`) | Synthetic-data-trained sentence-level factuality verifier | No (verifier) | No | Pretrained | Used here as post-hoc evaluator (`MiniCheck-DeBERTa-v3-Large`), **never** as gate feature |
| **CRC** (Angelopoulos et al., ICLR 2024, `arXiv:2208.02814`) | Finite-sample distribution-free marginal risk control for monotone losses | Wrapper | No | Yes | Controls `E[I(accept) * L] <= alpha`, **not** conditional risk `E[L | accept]`; we add Cluster-CRC |
| **Sufficient Context** (Joren et al., ICLR 2025, `arXiv:2411.06037`) | Context sufficiency autorater + self-confidence logistic head | No (abstention) | No | Autorater + LR | Implemented as `Sufficient-Context-Gate` (lightweight NLI/ret proxy + `gen_nll` LR, no LLM autorater) |
| **Adaptive-k** (Taguchi et al., EMNLP 2025, `2025.emnlp-main.1017`) | Largest sorted similarity score gap (single-pass) | Yes (1 call) | No | Yes (buffer tuned on dev here) | Designed for long-context / large pools; here evaluated on 10–12 passages snapped to depth grid |
| **SeaKR** (ACL 2025) | Internal hidden-state self-aware uncertainty for trigger/rerank | Yes | No (hidden states) | Yes | Requires layer-level internal state access; noted as future comparator |
| **Axiomatic RAG UQ** (Soudani et al., ACL 2025 Findings, `2025.findings-acl.852`) | Five axioms for RAG UE + lightweight retriever–generator calibration | No (UQ study) | No | Yes | Implemented as `Axiomatic-UE Gate` (training-free geometric interaction of `exp(-NLL)`, `ret_top1_prob`, `nli_max_entail`) |
| **AdaCAD** (arXiv 2024/2025) | JSD-scaled dynamic contrastive decoding between context and parametric priors | Decoding-time | No | Yes | Operates on logits with vs without context; distinct from multi-depth stopping |
| **AB-RAG** (Kamthan, 2026, `arXiv:2606.29090`) | Iterative loop: model certainty + evidence agreement + retrieval score variance | Yes (iterative) | No (independent per depth) | **Yes** | **Both** faithful training-free `AB-RAG-TF` AND dev-fitted `AB-RAG (Learned)` are now implemented |
| **NCD-Gate *(this repo)*** | Strictly nested prefix trajectory (`stab_exact`, `stab_f1`, `stab_embed_cos`, $\Delta\text{NLL}$, $\Delta H$, $\Delta\text{margin}$, $\Delta\text{entail}$, `abstain_flip`) + $(U_{\text{ret}}, U_{\text{gen}}, U_{\text{grd}})$ | Yes (iterative) | **Yes** ($k_{t-1}\!\to\!k_t$) | Learned LR (`C` tuned on dev Brier) | Requires NLI compute (+~2.5s/call on CPU) and supervised `dev` fit |

---

## 4. Genuine Research Gap & Formal Mathematical Hypothesis

### What Is *Not* Novel (Avoid Manufacturing Novelty)
- Adaptive context sizing (`Adaptive-k`), iterative budgeted stopping (`AB-RAG`), sufficiency-gated selective abstention (`Sufficient Context`), axiomatic retriever–generator UE (`Soudani et al.`), and Split CRC (`Angelopoulos et al.`) are **all already established** in 2024–2026 literature. Combining them with logistic regression does not, by itself, establish novelty.

### The Narrow, Falsifiable Research Gap
Existing iterative stopping policies (`AB-RAG`, `Confidence-Only`, `Sufficient Context`) evaluate each retrieval depth $k_t$ as a **stateless snapshot**, discarding how the generator's answer, confidence, and grounding **evolve across strictly nested prefix expansions** $C_{k_1} \subset C_{k_2} \subset \dots \subset C_{k_T}$ (where higher-ranked passages remain verbatim and only the trailing passage may be trimmed). Crucially, *answer stability alone* is vulnerable to parametric persistence when no supporting evidence is present, while *NLI grounding alone* suffers from both **false negatives** (short boolean / multi-hop synthesis answers) and **false positives** (adversarial distractors in SQuAD v2).

### Formal Mathematical Formulation

Let $q$ be a query and $(p_{(1)}, \dots, p_{(M)})$ the ranked candidate pool with scores $s_{(1)} \ge \dots \ge s_{(M)}$. Define strictly nested contexts for depths $k_1 < k_2 < \dots < k_T$ under token budget $B$:
$$C_{k_t} = \text{PrefixTrim}_B\big(p_{(1)}, \dots, p_{(k_t)}\big), \qquad \forall\, t_1 < t_2:\ \text{full passages of } C_{k_{t_1}} \subseteq C_{k_{t_2}}.$$
At step $t$, the pipeline produces answer $\hat{y}_t$, white-box token telemetry $U^{\text{gen}}_t$, retrieval summary $U^{\text{ret}}$ (static across $t$), and grounding vector $U^{\text{grd}}_t$ (NLI entailment $e_t$, contradiction $c_t$, lexical span overlap). For $t \ge 2$, define the **causal cross-depth trajectory vector**:
$$\Delta_t = \Big[\mathbb{I}(\hat{y}_t = \hat{y}_{t-1}),\ \text{F1}(\hat{y}_t,\hat{y}_{t-1}),\ \cos(\phi(\hat{y}_t),\phi(\hat{y}_{t-1})),\ \text{NLL}_t - \text{NLL}_{t-1},\ H_t - H_{t-1},\ m_t - m_{t-1},\ e_t - e_{t-1},\ |\text{abs}_t - \text{abs}_{t-1}|,\ \text{abs}_{t-1}\Big].$$
The calibrated error risk estimator is $\hat{r}_t = f_\theta(U^{\text{ret}}, U^{\text{gen}}_t, U^{\text{grd}}_t, \Delta_t) \in [0,1]$ (with separate depth-0 head without $\Delta_t$), fit strictly on `dev` via group-OOF Brier minimization.

The 3-action stopping policy $\pi(\tau_{\text{stop}}, \tau_{\text{futile}})$ selects at step $t$:
$$a_t = \begin{cases} \text{ACCEPT}(\hat{y}_t) & \text{if } \hat{r}_t \le \tau_{\text{stop}} \\ \text{ABSTAIN}_{\text{futile}} & \text{if } t \ge 2 \land \hat{r}_t \ge \tau_{\text{futile}} \land (e_t - e_{t-1}) \le \delta_e \land e_t < e_{\min} \\ \text{EXPAND}(k_{t+1}) & \text{otherwise (stopping at } k_T\text{).} \end{cases}$$
Optional finite-sample Split Cluster-CRC abstention enforces $\frac{1}{|\mathcal{C}_{\text{cal}}|+1}\big(\sum_{c \in \mathcal{C}_{\text{cal}}} \bar{L}_c(\hat{\lambda}) + b_{\max}\big) \le \alpha$, where $\bar{L}_c(\lambda) = \frac{1}{|c|}\sum_{i \in c} \mathbb{I}(\hat{r}_i \le \lambda)\,\ell_i$.

### Falsifiable Hypotheses (Evaluated Honestly in `PILOT_RESULTS.md`)
- **H1 (Incremental Value of Trajectory Features):** For $t \ge 2$ on held-out clusters, $\Delta\text{AUROC}(\text{NCD-Gate} - \text{NCD-NoStability}) > 0$ and $\Delta\text{AURC} < 0$, with the cluster-bootstrap 95% CI excluding 0.
- **H2 (Stability × Grounding Failure Separation — Filtering Abstentions):** Restricting to non-abstaining predictions ($\text{abs}_t = 0$), `Stable + Ungrounded` answers exhibit strictly higher error rate ($F_1 < 0.5$) and lower independent verification support than `Stable + Grounded` answers ($p < 0.05$, Fisher/cluster-perm), *after* separating NLI false negatives from genuine ungrounded errors.
- **H3 (Matched-Cost Pareto Dominance):** At equal cumulative SLM calls, cumulative input tokens, or uncached end-to-end latency (including NLI compute!), $\pi_{\text{NCD-Gate}}$ achieves higher QA F1 (and `f1_context_faithful`) than `Adaptive-k`, `AB-RAG-TF`, `AB-RAG (Learned)`, `Sufficient-Context-Gate`, `Axiomatic-UE Gate`, and `UABA-Orig`.
