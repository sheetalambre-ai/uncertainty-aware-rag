# Failure-Case Analysis & Full-Scale Go/No-Go Verdict — NCD-Gate (v0.3.0)

**Generated from:** `analysis/pilot_v2/failure_cases_flan_t5_pilot_v2.csv`, `analysis/pilot_v2/failure_cases_qwen15b_pilot_v2.csv`, and Pilot v2 interaction re-evaluation (`2026-12-20`).

---

## 1. Quantitative Failure-Case Breakdown (Held-Out Test Split)

| Failure Category | Definition | `flan_t5_pilot_v2` (`n_test=120`) | `qwen15b_pilot_v2` (`n_test=24`) |
| :--- | :--- | :---: | :---: |
| **1. Adversarial FP Grounding** | `is_answerable=0`, `abstained=0`, `nli_max_entail >= 0.5` | `33` rows / **`9` uniq Q** | `3` rows / **`1` uniq Q** |
| **2. NLI FN Grounding** | `abstained=0`, `f1 >= 0.5`, `nli_max_entail < 0.5` | `49` rows / **`13` uniq Q** | `0` rows / `0` uniq Q |
| **3. True Non-Abstaining Lock-In** | `depth_idx >= 1`, `abstained=0`, `stab_exact=1`, `nli < 0.5`, `f1 < 0.5` | `27` rows / **`12` uniq Q** | `2` rows / **`1` uniq Q** |
| **4. Premature Early-Stop Regret** | `NCD-Gate` stopped at `k < max_k` (`f1 < 0.5`) when deeper `k' > k` achieved `f1 >= 0.5` | **`1` uniq Q** | **`1` uniq Q** |
| **5a. CRC(0.20) Over-Abstention** | `crc_abstained=1` on `raw_error=0` | **`31` uniq Q** | **`9` uniq Q** |
| **5b. CRC(0.20) Accepted Error** | `crc_abstained=0` on `raw_error=1` | **`20` uniq Q** | **`1` uniq Q** |

---

## 2. Concrete Verbatim Failure Examples & Root Causes

### Category 1 — Adversarial Distractor False-Positive Grounding (Cross-Model Failure!)
Both SLMs **AND** DeBERTa NLI were fooled by the exact same SQuAD v2 adversarial paragraph:
- **Flan-T5** (`squad_v2`, `k=1`, `is_answerable=0`): prediction `"Cobham-Edmonds"`, `gen_nll=0.016`, **`nli_max_entail=0.925`** (`f1=0.0`). Also `"late 17th century"`, `gen_nll=0.299`, **`nli_max_entail=0.992`** (`f1=0.0`).
- **Qwen2.5-1.5B** (`squad_v2`, `k=1`, `is_answerable=0`): prediction `"Cobham-Edmonds thesis"`, `gen_nll=0.008`, **`nli_max_entail=0.834`** (`f1=0.0`).
- **Why it breaks RAG UQ:** Neither token certainty (`NLL ~ 0.01`) nor NLI entailment (`>0.83`) can detect a *subtle entity/premise mismatch* inside an adversarial passage. Both models repeat the same unanswerable span confidently across depths (`Stable + Grounded`!), so **CRC(0.20) accepts it on BOTH models**.

### Category 2 — NLI False-Negative Grounding (Multi-Hop Synthesis Gap)
- **Flan-T5** (`hotpotqa_multihop`, `k=1`, `is_answerable=1`):
  - Prediction `"Griffon Bleu de Gascogne"` == gold (**`f1=1.0`**, `gen_nll=0.001`), yet **`nli_max_entail=0.010`**.
  - Prediction `"Martin Lawrence"` == gold (**`f1=1.0`**, `gen_nll=0.121`), yet **`nli_max_entail=0.125`**.
- **Root cause:** DeBERTa NLI checks single-passage hypothesis entailment against the top-2 chunks individually (`"The answer to the question '{q}' is {pred}."`), which fails when the answer requires bridging two passages or extracting a proper noun absent from the phrasing template.

### Category 3 — Genuine Non-Abstaining Parametric Lock-In Candidates
- **Flan-T5** (`hotpotqa_multihop`): `"Welsh Marches"` vs gold `"Britain in Bloom"` (`k=2`, `nli=0.160`, `gen_nll=0.225`); `"Virginia"` vs gold `"Oklahoma"` (`k=6`, `nli=0.028`, `gen_nll=0.801`).
- **Qwen2.5-1.5B** (`hotpotqa_fullwiki`): `"Square Enix"` vs gold `"Crystal Dynamics"` (`k=2`, `nli=0.079`, `gen_nll=0.228`).
- **Key finding:** These real lock-in cases exist, **but are far rarer than raw `Stable + Ungrounded` tables implied** once `"unknown"` abstentions (`8/24` on Flan-T5, **`16/18` (`88.9%`) on Qwen!**) are separated into their own 5th state `"Abstained"`.

### Category 4 — Premature Early-Stop Regret (Rare!)
- Only **`1` question** on Flan-T5 (`squad_v2`, stopped at `k=4` with `"direction of the velocity vector"`) and **`1` question** on Qwen (`boolq`, stopped at `k=1` with `"unknown"` vs gold `"no"`). The risk gate is **not** failing primarily due to stopping too early.

### Category 5 — CRC Coverage–Error Trade-Off
- At `alpha=0.20` on `flan_t5_pilot_v2` (`n_cal=48`), `ClusterCRC` refused **`31` correct** answers while still accepting **`20` errors** (including `"Cobham-Edmonds"` and `"60"`). On `qwen15b_pilot_v2` (`n_cal=9`), it refused **`9` correct** answers (`coverage=20.8%`) and still accepted `"Cobham-Edmonds thesis"`.

---

## 3. Interaction Features (`stab_x_entail`, `stab_x_ungrounded`, `flipped_x_ungrounded`) Impact & Ablation Catch

- **Flan-T5 (`n_test=120`):** Adding the 3 non-abstaining interaction features slightly increased `NCD-Gate` policy F1 (`0.617 → 0.620`, EM `0.542 → 0.550`, `unsupported_answer 0.117 → 0.075`), while leaving calibration AUROC essentially unchanged (`0.6667 → 0.6648`, AURC `0.3071 → 0.3081`).
- **Qwen2.5-1.5B (`n_test=24`):** `NCD-Gate` AUROC moved `0.8361 → 0.8260` (Brier improved `0.1739 → 0.1666`, adaptive-ECE improved `0.1742 → 0.1343`).
- **Critical Ablation Leak Caught & Fixed:** Putting `stab_x_*` and `stab_entail_delta` inside `STAB_COLS` inadvertently leaked NLI entailment into `NCD-NoGrounding`, temporarily jumping Qwen's `NCD-NoGrounding` AUROC from `0.6791 → 0.8345`. Fixed immediately in [policies.py](file:///c:/Users/Sheetal/Desktop/Code/uncertainty-rag/uncertainty_rag/policies.py) by excluding `_NLI_DERIVED_STAB` from `NCD-NoGrounding`, guarded by a new regression test (`test_ncd_no_grounding_has_zero_nli_derived_features`).

---

## 4. Scripts Ready-to-Run (Deferred for Time Budget)

Both controlled pilots below are implemented and ready to run immediately after this session (skipped here because wall-clock hit `08:37` IST before the `08:43:55` deadline):
- **Controlled Retrieval-Corruption Stress Test (`0%` vs `100%` drop):** `python run_corruption_pilot.py` (~4 min CPU).
- **MiniCheck Cross-Check on Non-Abstaining RQ2 Transitions:** `python analyze_failures.py` (~3 min CPU).

---

## 5. Honest Go / No-Go Verdict for Full-Scale GPU Evaluation

> [!IMPORTANT]
> **Overall Verdict: CONDITIONAL GO (with mandatory redesign of grounding & benchmark hygiene — NO-GO as a raw "NCD-Gate beats baselines on F1" paper).**

| Component / Hypothesis | Verdict | Evidence-Based Rationale |
| :--- | :---: | :--- |
| **Benchmark / Audit Pipeline (`uncertainty_rag/`)** | **GO** | Zero leakage verified, strict nesting, realistic uncached latency, ethical dual metrics, faithful 2025–2026 baselines, passing unit/regression tests. |
| **H1: Cross-Depth Trajectory Beats Static `ret+gen+NLI`** | **CONDITIONAL GO** | Modest positive point deltas before interaction tuning (`+0.010` Flan-T5, `+0.042` Qwen `depth_gt1`), CIs still cross 0 at pilot scale. Worth testing at `n_test >= 1,100` on GPU with uncontaminated open-pool retrieval (`N≥1000`). |
| **H2: Raw `Stable + Ungrounded` = "Parametric Lock-In"** | **NO-GO (Redesign Required)** | Heavily confounded by `"unknown"` abstentions (`88.9%` on Qwen), NLI false negatives (`13` uniq Q on Flan-T5), and adversarial FP grounding (`"Cobham-Edmonds"` fooled NLI at `0.83–0.99`). **Must** separate `"Abstained"` (5-state diagnostic), replace/augment NLI with a premise-checking verifier, and audit with a non-DeBERTa judge + human labels. |
| **H3: Policy F1 Superiority Over Baselines** | **NO-GO as Headline Claim** | `p_holm = 1.0` on Flan-T5 (`+0.008` to `+0.017` over `AB-RAG-TF`/`Adaptive-k`), and negative (`-0.042`, 1 question) on Qwen (`n_test=24`). Reframe full-scale study around **Pareto risk–coverage & token/latency efficiency at matched cost** (where `NCD-Gate` *did* beat `AB-RAG-TF` and `Sufficient-Context-Gate`). |
| **CRC Wrapper (`NCD-Gate+ClusterCRC`)** | **CONDITIONAL GO** | Mathematically sound Cluster-CRC reduces conditional risk (`0.45 → 0.27–0.35` on Flan-T5), but requires **`n_cal >= 200` clusters** and a **stronger premise-aware verifier** to stop accepting adversarial distractors like `"Cobham-Edmonds"`. |
