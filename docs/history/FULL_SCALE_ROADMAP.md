# Full-Scale GPU Roadmap — Uncertainty-RAG / NCD-Gate

This roadmap specifies what is required to move from the audited **pilot v2** state (`n_test=120` Flan-T5, `n_test=24` Qwen2.5-1.5B, CPU-only) to a defensible, publication-grade empirical study.

---

## 1. Prerequisites: Fixing Remaining Scientific & Contamination Risks

1. **Eliminate pretraining/Flan contamination (`hotpotqa_multihop` train split):**
   - Replace `hotpot_qa ("fullwiki", split="train")` with strictly uncontaminated evaluation splits: e.g., **post-cutoff QA datasets**, **QASPER** (`allenai/qasper`, CC BY 4.0, scientific full-text QA with unanswerables), **MuSiQue** (Apache 2.0/CC BY, multi-hop with distractors), or **BEIR** open-domain retrieval benchmarks.
2. **Real open-domain retrieval pools (`N >= 1000`–`100,000` passages):**
   - Move beyond pre-packaged `10–12`-passage candidate sets so retrieval entropy, score gaps (`Adaptive-k`), and depth-expansion dynamics (`k in {1, 2, 4, 8, 12, 16}`) reflect realistic production RAG.
3. **Orthogonal factual-consistency verification (beyond DeBERTa-v3):**
   - Pair `NLIGrounder` (`deberta-v3-base-mnli-fever-anli`) with a **non-DeBERTa** verifier (e.g., an open Apache-2.0 7B/8B LLM-judge or span-entailment model using a different architecture and prompt format) plus human audit of `~100` stratified `Stable + Ungrounded` and `Stable + Grounded` examples to measure true NLI false-negative and adversarial-distractor false-positive rates.
4. **Separate non-abstaining RQ2 definition & `hotpotqa_fullwiki` (`num_supporting_present=0`) policy:**
   - Pre-register `abstained == 0` filtering for RQ2 ("Parametric Lock-In") analysis, and report both standard QA `f1` and `f1_context_faithful` (or move `num_supporting_present == 0` explicitly into an unanswerable/abstention evaluation track).
5. **Add missing 2025–2026 baselines faithfully:**
   - Implement **SeaKR** (ACL 2025, hidden-state self-aware uncertainty, requires model forward hooks) and **AdaCAD** (JSD-scaled contrastive decoding between context and no-context passes) alongside `Adaptive-k`, `AB-RAG-TF`, `Sufficient-Context-Gate`, and `Axiomatic-UE Gate`.
6. **Add CC BY-SA artifact hygiene:**
   - Keep `cache/*.sqlite` gitignored; store only dataset IDs (not verbatim dataset text) in redistributed evaluation outputs, or ship derived CSVs under explicit CC BY-SA 4.0/3.0 notices separate from the `MIT` codebase.

---

## 2. Target Experimental Matrix (GPU)

| Dimension | Pilot v2 (Completed Here, CPU) | Full-Scale Target (GPU) |
| :--- | :--- | :--- |
| **Datasets** | 4 datasets (`squad_v2`, `hotpotqa_multihop`, `hotpotqa_fullwiki`, `boolq`), closed pool `10–12` docs | 4–5 datasets adding `QASPER` / `MuSiQue` + open-domain retrieval (`N >= 1000` docs/query) |
| **Sample size / dataset** | `n=60` (Flan-T5), `n=48` (Qwen2.5-1.5B) | `n >= 800` per dataset (`dev=200`, `cal=200`, `test=400`) → **`1,600+` test queries** |
| **Seeds** | `1` (`seed=42`) | `3` independent split seeds (`42, 123, 2026`) reported as mean ± std |
| **Generator Models (all permissive)** | `flan-t5-base` (250M), `Qwen2.5-1.5B-Instruct` (1.5B) | Add `HuggingFaceTB/SmolLM2-1.7B-Instruct` (already cached, Apache 2.0) + `Qwen2.5-7B-Instruct` (Apache 2.0) |
| **Depths & Budgets** | `[1,2,4,6]` (`max_ctx=384`) / `[1,2,4]` (`max_ctx=320`) | `[1, 2, 4, 6, 8, 12]` (`max_ctx=1024–2048` on causal SLMs; `384–448` on Flan-T5) |
| **Retrieval Corruption** | Clean pools only (plus natural 0/1/2 in `hotpotqa_fullwiki`) | Controlled supporting-passage drop `{0%, 50%, 100%}` + distractor injection |
| **Cost-Penalty Sweep** | 4 values `{0.0, 0.01, 0.025, 0.05}` | Dense Pareto sweep `{0.0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.10}` + **matched GPU wall-clock latency & FLOPs** |
| **NLI Runtime Optimization** | Full DeBERTa-v3-base (`~2.5s`/call CPU) | GPU FP16/BF16 batched NLI (`~5–15ms`/call) + test lightweight distill/lexical cascade |

---

## 3. Statistical Power & Sample-Size Justification

Using paired binary/continuous effect approximations ($\alpha = 0.05$ two-sided, 80% power, Holm adjustment for ~8 primary comparisons → effective $\alpha' \approx 0.00625$, $z_{1-\alpha'/2} \approx 2.73$, $z_{0.80} = 0.84$, combined multiplier $\approx 3.57$):

- With paired F1 difference SD $\sigma_{\Delta} \approx 0.25$ and design effect $\text{DEFF} \approx 1.25$ (to account for SQuAD v2 article clustering):
  $$n_{\text{test}} \approx \text{DEFF} \cdot \left(\frac{3.57 \cdot \sigma_\Delta}{\Delta}\right)^2$$
  - To detect $\Delta \text{F1} = +0.03$: $n_{\text{test}} \approx 1.25 \cdot (3.57 \cdot 0.25 / 0.03)^2 \approx \mathbf{1{,}106}$ test questions.
  - To detect $\Delta \text{F1} = +0.02$: $n_{\text{test}} \approx \mathbf{2{,}489}$ test questions.
- **Pilot v2 takeaway:** At `n_test = 120` (Flan-T5), the minimum detectable paired F1 difference at 80% power is roughly `±0.09`, explaining why `+0.014` to `+0.053` F1 differences had `p_holm = 1.0`.
- **CRC calibration size:** To achieve finite-sample `alpha = 0.10` with slack $\le 0.005$ from the $b_{\max}/(n_{\text{cal}}+1)$ term requires **$n_{\text{cal}} \ge 200$ clusters** (not just questions). For `alpha = 0.05`, target $n_{\text{cal}} \ge 400$ clusters.
- **Risk-estimator training size:** With `39` features in `NCD-Gate`, `n_dev >= 200` questions (`600–1200` query-depth rows) gives `15–30×` rows per feature; also evaluate feature-selection / elastic-net / gradient-boosted trees with nested `GroupKFold`.

---

## 4. Realistic Publication Criteria

Before submitting a workshop or conference paper claiming **NCD-Gate** as a contribution, **all four** of the following gates must pass on GPU:

1. **H1 Confirmed Across ≥ 2/3 Model Families:** `NCD-Gate` significantly beats `NCD-NoStability` (cluster-bootstrap 95% CI on `ΔAUROC` excludes 0, `ΔAURC < 0`) at `depth_gt1`, confirming cross-depth trajectory signals carry independent information beyond static single-depth `ret+gen+NLI`.
2. **H2 Confirmed After Filtering Abstentions & Human/LLM Audit:** Non-abstaining `Stable + Ungrounded` answers show a statistically significant higher true hallucination/error rate than `Stable + Grounded` (`p < 0.01`), with `<25%` NLI false negatives verified on a manual audit sample.
3. **H3 Matched-Cost Advantage (Including NLI Latency/FLOPs):** On GPU, `NCD-Gate` or `NCD-Gate-3Action` achieves a Pareto-dominating F1 (or `f1_context_faithful`) vs **wall-clock latency AND total FLOPs** trade-off against `Adaptive-k`, `AB-RAG-TF`, `Sufficient-Context-Gate`, `Axiomatic-UE Gate`, `SeaKR`, and `UABA-Orig`.
4. **Honest Fallback Framing (If H1/H3 Fail at Scale):** Even if `NCD-Gate` does *not* outperform `AB-RAG-TF` or `Sufficient-Context-Gate` in F1, a rigorous **negative/diagnostic paper** documenting (a) when cross-depth stability adds signal vs fails (RLHF overconfidence vs encoder-decoder calibration), (b) false-positive adversarial grounding vs false-negative NLI abstention traps, and (c) Cluster-CRC coverage limits under finite budgets is genuinely valuable and publishable at ACL/EMNLP workshops.
