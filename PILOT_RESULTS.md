# Pilot Results Report — Uncertainty-RAG / NCD-Gate (v0.3.0)

> [!IMPORTANT]
> **Pilot-Scale Disclaimer:** All results below are **CPU-only pilot evaluations** (`n_test = 120` on `google/flan-t5-base`, `n_test = 24` on `Qwen/Qwen2.5-1.5B-Instruct`) designed to audit methodology, verify zero leakage, test faithful 2025–2026 baselines, and size full-scale GPU experiments. **No publication-level superiority claim is made.** See [FULL_SCALE_ROADMAP.md](FULL_SCALE_ROADMAP.md) for power calculations and GPU targets.

---

## 1. Distinction Between Prior v0.2.0 Runs and New Audited v0.3.0 Pilot v2 Runs

| Suite | Location | Split Mode | Latency Mode | `UABA-Orig` Cap | Reg. `C` | Baselines |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Prior v0.2.0 Portion** | `results/*_portion.*`, `analysis/*_portion.*` | `legacy` (shared neg pool — leaked 1 sup doc/ds!) | Cached lookup (`0.3 ms` NLI!) | Capped at `448` (`<512`) | Fixed `0.5` | Missing `AB-RAG-TF`, `Sufficient-Context-Gate`, `Axiomatic-UE` |
| **New Audited v0.3.0 Pilot v2** | `results/pilot_v2/*`, `analysis/pilot_v2/*`, `plots/pilot_v2/*` | **`isolated`** (**0** overlap verified across all splits/negatives) | **Uncached compute ms** (`1.6–2.5 s` NLI, `2.1–4.1 s` rerank) | Fixed (`max(448, base_budget)`) | Dev-OOF Brier tuned | Full suite incl. `AB-RAG-TF`, `AB-RAG (Learned)`, `Sufficient-Context-Gate`, `Axiomatic-UE Gate`, Cluster-CRC |

Prior `*_portion` files are preserved **untouched** on disk for audit provenance.

---

## 2. Experimental Protocol (Pilot v2)

- **Seed:** `42` | **Datasets (all verified CC BY-SA 3.0/4.0):** `squad_v2` (50/50 ans/unans), `hotpotqa_multihop` *(train split — see contamination caveat in [RESEARCH_AUDIT.md](RESEARCH_AUDIT.md))*, `hotpotqa_fullwiki` (stratified `0/1/2` supporting docs), `boolq` (50/50 yes/no).
- **Verified dataset integrity:** `100.0%` answer-in-supporting on `squad_v2` and `hotpotqa_multihop`; `0` empty passages; `0` unanswerables labeled supporting.
- **Verified zero leakage (`splits_*.json`):** `0` ID overlap, `0` group overlap, `0` `sup∩sup`, `0` `sup∩neg`, and `0` distractor overlap across all 3 split pairs on both Pilot A and Pilot B.
- **Pilot A — `google/flan-t5-base` (Apache 2.0, 250M, Seq2Seq):** `n_per_dataset=60` (`n_total=240`: `dev=72, cal=48, test=120`), `depths=[1,2,4,6]`, `max_context_tokens=384` (**0** nested prompts `>512`, max `498`). Note: `UABA-Orig` expanded past `384` on `10/120` test items (max `560`). Total runtime: `4347.0s` (+ `327.5s` re-eval with new baselines).
- **Pilot B — `Qwen/Qwen2.5-1.5B-Instruct` (Apache 2.0, 1.5B, Causal):** `n_per_dataset=12` (`n_total=48`: `dev=15, cal=9, test=24`), `depths=[1,2,4]`, `max_context_tokens=320` (max `450` tokens). Total runtime: `2424.5s`.
- **Third Local Model — `HuggingFaceTB/SmolLM2-1.7B-Instruct` (Apache 2.0, 1.7B, Causal):** Verified cached locally (`model.safetensors`, 3.42 GB). Float32 CPU load probe stalled `>163s` (cancelled cleanly — 6.85 GB FP32 allocation thrashing). Deliberately deferred to GPU in [FULL_SCALE_ROADMAP.md](FULL_SCALE_ROADMAP.md).
- **Held-out MiniCheck on Pilot v2:** Deliberately skipped inside the 3-hour CPU budget after Pilot B finished at `08:07` (prior `flan_t5_portion` MiniCheck results remain available under `analysis/minicheck_portion_flan_t5_portion.csv`).

---

## 3. Pilot A Results — `google/flan-t5-base` (`n_test = 120`, `dev=72, cal=48`)

### 3.1 Policy Comparison (Exact Cumulative Cost & Realistic Uncached CPU Latencies)

| Policy | F1 | F1 (Ctx-Faithful) | EM | Gold Rec. | Cov. | Halluc. (unans) | Unsup. Ans. | SLM Calls | NLI Calls | Input Tok | Gen Tok | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NCD-Gate` | **0.617** | **0.592** | **0.542** | 0.725 | 0.900 | 0.067 | 0.117 | 1.267 | 1.267 | **290.0** | 3.77 | 5297.0 |
| `Sufficient-Context-Gate` *(ICLR'25 proxy)* | **0.617** | **0.592** | **0.542** | 0.733 | 0.917 | 0.067 | 0.092 | 1.708 | 1.708 | 479.8 | 4.46 | 7764.6 |
| `AB-RAG-TF` *(arXiv:2606.29090)* | 0.612 | 0.587 | 0.533 | 0.742 | 0.917 | 0.075 | 0.083 | 2.050 | 2.050 | 622.9 | 5.87 | 10163.2 |
| `Axiomatic-UE Gate` *(ACL'25 proxy)* | 0.611 | 0.586 | **0.542** | 0.717 | 0.925 | 0.075 | 0.108 | 1.508 | 1.508 | 407.7 | 3.95 | 6827.4 |
| `NCD-Gate-3Action` *(active!)* | 0.609 | 0.584 | 0.533 | 0.725 | 0.883 | 0.067 | 0.108 | 1.225 | 1.225 | 271.8 | 3.68 | 5043.7 |
| `UABA-Orig` *(repaired cap)* | 0.605 | 0.588 | 0.525 | **0.775** | 0.908 | 0.083 | 0.142 | 1.000 | 0.000 | 435.6 | 3.35 | 4684.2 |
| `NCD-NoTokenConf` | 0.605 | 0.580 | 0.533 | 0.733 | 0.917 | 0.075 | 0.083 | 1.700 | 1.700 | 466.2 | 5.10 | 7813.9 |
| `NCD-NoRetScore` | 0.604 | 0.579 | 0.533 | 0.742 | 0.892 | 0.075 | 0.083 | 1.867 | 1.867 | 542.6 | 6.00 | 9651.6 |
| `Adaptive-k` *(EMNLP'25)* | 0.603 | 0.578 | 0.533 | **0.775** | 0.900 | 0.075 | 0.083 | 1.000 | 0.000 | 395.1 | 3.22 | 4836.1 |
| `AB-RAG (Learned)` | 0.602 | 0.577 | 0.533 | 0.725 | 0.917 | 0.067 | 0.100 | 1.675 | 1.675 | 472.1 | 4.23 | 7940.2 |
| `NCD-NoStability` | 0.602 | 0.577 | 0.533 | 0.708 | 0.900 | 0.067 | 0.125 | 1.058 | 1.058 | 219.1 | 3.23 | 4313.4 |
| `Confidence-Only Gate` | 0.594 | 0.577 | 0.525 | 0.708 | 0.892 | 0.067 | 0.125 | 1.017 | 0.000 | 203.1 | 3.05 | **2395.0** |
| `Fixed-k1` | 0.594 | 0.577 | 0.525 | 0.708 | 0.883 | 0.067 | 0.125 | 1.000 | 0.000 | 199.3 | 2.98 | 2380.7 |
| `NCD-NoGrounding` | 0.594 | 0.577 | 0.525 | 0.708 | 0.892 | 0.067 | 0.125 | 1.033 | 0.000 | 210.1 | 3.10 | 2454.9 |
| `Fixed-k4` / `Fixed-k6` | 0.594 | 0.569 | 0.517 | **0.775** | 0.892 | 0.067 | 0.100 | 1.000 | 0.000 | 447.5 / 457.0 | 3.10 | 6055.7 / 6539.9 |
| `Fixed-k2` | 0.586 | 0.561 | 0.517 | 0.758 | 0.892 | 0.075 | 0.092 | 1.000 | 0.000 | 336.3 | 3.23 | 3428.1 |
| `TopK` | 0.564 | 0.547 | 0.483 | 0.733 | 0.875 | 0.083 | 0.100 | 1.000 | 0.000 | 421.6 | 3.11 | 4151.9 |
| `NCD-Gate+CRC(0.30)` | 0.544 | 0.552 | 0.483 | 0.725 | 0.742 | 0.067 | 0.058 | 1.267 | 1.267 | 290.0 | 3.77 | 5297.0 |
| `NCD-Gate+CRC(0.20)` | 0.480 | 0.513 | 0.425 | 0.725 | 0.567 | 0.050 | 0.008 | 1.267 | 1.267 | 290.0 | 3.77 | 5297.0 |
| `NCD-Gate+ClusterCRC(0.15)` | 0.372 | 0.430 | 0.333 | 0.725 | 0.433 | 0.050 | 0.000 | 1.267 | 1.267 | 290.0 | 3.77 | 5297.0 |
| `NCD-Gate+CRC(0.10)` | 0.339 | 0.414 | 0.308 | 0.725 | 0.358 | 0.033 | 0.000 | 1.267 | 1.267 | 290.0 | 3.77 | 5297.0 |

**Cluster-paired significance vs `NCD-Gate` (`analysis/pilot_v2/paired_tests_flan_t5_pilot_v2.csv`, Holm-Bonferroni):**
- **F1:** **NO statistically significant differences** vs any non-CRC baseline (all `p_wilcoxon_holm = 1.0`, `p_perm_holm = 1.0`).
- **Input tokens (significant reductions):** `AB-RAG-TF` (**−333.0**, `p_wilcox_holm<0.0001`), `Sufficient-Context-Gate` (**−189.8**, `p_wilcox_holm=0.0004`), `AB-RAG (Learned)` (**−182.1**, `p_wilcox_holm=0.0031`), `UABA-Orig` (**−145.7**, `p_wilcox_holm<0.0001`), `TopK` (**−131.6**, `p_wilcox_holm<0.0001`), `Adaptive-k` (**−105.1**, `p_wilcox_holm<0.0001`).
- **Uncached CPU latency:** Significantly **faster** than `AB-RAG-TF` (**−4.87 s**, `p_wilcox_holm<0.0001`), `AB-RAG (Learned)` (**−2.64 s**, `p_wilcox_holm=0.0045`), `Sufficient-Context-Gate` (**−2.47 s**, `p_wilcox_holm=0.0007`), and `Fixed-k6` (**−1.24 s**, `p_wilcox_holm=0.0185`). Significantly **slower** than zero-NLI `Fixed-k1` (**+2.92 s**), `Confidence-Only` (**+2.90 s**), `NCD-NoGrounding` (**+2.84 s**), and `TopK` (**+1.15 s**, `p_wilcox_holm=0.0236`).

### 3.2 Cost-Penalty Frontier Sweep (`analysis/pilot_v2/cost_frontier_flan_t5_pilot_v2.csv`)

- `cost_penalty=0.000`: `AB-RAG-TF` (`0.606`, `882.6` tok) slightly edges `NCD-Gate` (`0.602`, `778.6` tok).
- `cost_penalty=0.010`: `NCD-Gate` **highest F1 (`0.620`, `508.4` tok)** vs `Sufficient-Context-Gate` (`0.617`, `479.8` tok), `AB-RAG-TF` (`0.612`, `622.9` tok).
- `cost_penalty=0.025`: `NCD-Gate` **(`0.617`, `290.0` tok, `5.30s`)** vs `Sufficient-Context-Gate` (`0.617`, `479.8` tok, `7.76s`).
- `cost_penalty=0.050`: `NCD-Gate` **(`0.617`, `290.0` tok, `5.30s`)** vs `Axiomatic-UE Gate` (`0.611`, `407.7` tok), `AB-RAG-TF` (`0.601`, `341.6` tok), `AB-RAG (Learned)` (`0.594`, `203.1` tok).

### 3.3 Calibration & Risk–Coverage (`dev → test`, cluster-bootstrap 95% CIs vs `NCD-Gate`)

| Model (`all_depths`, `n=480`) | AUROC | ΔAUROC vs NCD `[95% CI]` | AUPRC | ECE | Brier | AURC | Selected `C` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NCD-Gate`** | **0.6667** | `0.0000` | 0.6042 | 0.0716 | **0.2214** | 0.3071 | `c0=0.5, c1=0.01` |
| `NCD-NoRetScore` | **0.6695** | `+0.0029 [-0.0380, +0.0490]` | **0.6231** | 0.1117 | 0.2271 | 0.3161 | `c0=1.0, c1=0.5` |
| `NCD-NoGrounding` | 0.6678 | `+0.0012 [-0.0369, +0.0366]` | 0.6065 | 0.0617 | **0.2214** | **0.3001** | `c0=0.05, c1=0.01` |
| `NCD-NoStability` | 0.6564 | `−0.0102 [-0.0269, +0.0080]` | 0.6160 | **0.0563** | 0.2218 | 0.3103 | `c=0.01` |
| `NCD-NoTokenConf` | 0.6251 | `−0.0415 [-0.1043, +0.0252]` | 0.5631 | 0.0705 | 0.2308 | 0.3299 | `c0=0.05, c1=0.01` |
| `Confidence-Only (exp(-NLL))` | 0.6149 | `−0.0517 [-0.1140, +0.0168]` | 0.5374 | 0.2331 | 0.2865 | 0.3281 | training-free |
| `AB-RAG (Learned)` | 0.6147 | `−0.0519 [-0.1050, +0.0048]` | 0.5690 | 0.0683 | 0.2290 | 0.3218 | `c=0.01` |
| `Sufficient-Context-Gate` | 0.6017 | `−0.0649 [-0.1252, +0.0030]` | 0.5729 | 0.0879 | 0.2311 | 0.3381 | `c=0.01` |
| `AB-RAG-TF` | 0.5845 | **`−0.0821 [-0.1419, −0.0195]`** | 0.5484 | 0.1503 | 0.2621 | 0.3342 | training-free |
| `Axiomatic-UE` | 0.5829 | **`−0.0837 [-0.1500, −0.0175]`** | 0.5086 | 0.2020 | 0.2781 | 0.3444 | training-free |

### 3.4 CRC Marginal vs Conditional Risk Audit (`cal_n = 48`, `cal_sufficient = True`)

| Mode | Target `alpha` | CRC Accept Rate | Final Cov. | Emp. Marginal Risk | Cluster Marg. Risk | Cond. Selective Risk | Overall F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Question / Cluster | `0.10` | `0.400` | `0.358` | `0.1106` *(+0.011)* | `0.1125` | `0.2766` | `0.339` |
| Question | `0.15` | `0.517` | `0.458` | `0.1530` *(+0.003)* | `0.1475` | `0.2961` | `0.389` |
| **Cluster** | **`0.15`** | `0.492` | `0.433` | **`0.1446`** | **`0.1379`** | `0.2942` | `0.372` |
| Question / Cluster | `0.20` | `0.625` | `0.567` | **`0.1700`** | **`0.1669`** | `0.2719` | `0.480` |
| Question / Cluster | `0.30` | `0.825` | `0.742` | **`0.2894`** | **`0.2915`** | `0.3508` | `0.544` |

*(Dev-tuned `C` improved conditional selective risk dramatically from `0.45–0.50` in v0.2.0 down to `0.27–0.35`. Note honestly: finite-sample CRC guarantees **expected** marginal risk across draws, so a single draw at `alpha=0.10` can slightly exceed `0.10` (`0.111`).)*

---

## 4. Pilot B Results — `Qwen/Qwen2.5-1.5B-Instruct` (`n_test = 24`, `dev=15, cal=9`)

> **Small-sample caveat:** `n_test = 24` means a single question changes F1 by **`±0.042`**. Treat Pilot B strictly as directional cross-family evidence.

### 4.1 Policy Highlights

- **NEGATIVE finding for `NCD-Gate` policy F1 on Qwen2.5-1.5B at `n_test=24`:** `Confidence-Only Gate` (`0.575`, `1.08` calls, `256.6` tok, `9.2s`), `Axiomatic-UE Gate` (`0.575`, `1.13` calls, `279.1` tok, `11.5s`), `AB-RAG-TF` (`0.575`, `1.29` calls, `336.3` tok, `14.2s`), `AB-RAG (Learned)` (`0.575`, `2.00` calls, `612.1` tok, `24.4s`), and `Sufficient-Context-Gate` (`0.575`, `1.79` calls, `536.0` tok, `20.8s`) all scored **`0.575`**, edging `NCD-Gate` (`0.533`, `1.50` calls, `407.3` tok, `16.9s`) and `Adaptive-k` (`0.533`, `376.5` tok, `12.6s`) by **1 question**. `NCD-Gate` beat `UABA-Orig` (`0.492`) and `TopK` (`0.450`).
- **Dual scoring (`f1_context_faithful`):** Qwen2.5-1.5B gained **`+0.083`** (`0.575 → 0.658` / `0.533 → 0.617`) because it faithfully abstained on `hotpotqa_fullwiki` `0`-supporting questions.
- **CRC (`n_cal=9`, `cal_sufficient=False`):** Properly abstained on `100%` at `alpha <= 0.15` (`coverage=0.000`) and retained only `20.8%` coverage at `alpha in {0.20, 0.30}` (`marginal_risk=0.0417`).

### 4.2 Calibration & Risk–Coverage (`dev → test`, `all_depths` / `depth_gt1`)

| Model | AUROC (`all`) | ΔAUROC vs NCD `[95% CI]` | AUPRC | AURC | AUROC (`depth_gt1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`NCD-Gate`** | **0.8361** | `0.0000` | 0.7953 | **0.2257** | 0.8182 |
| `NCD-NoTokenConf` | 0.8143 | `−0.0218 [-0.0535, +0.0008]` | 0.7638 | 0.2412 | 0.7937 |
| `AB-RAG-TF` *(training-free)* | 0.8112 | `−0.0249 [-0.1927, +0.1391]` | **0.8536** | 0.2488 | 0.8042 |
| `NCD-NoRetScore` | 0.8065 | `−0.0295 [-0.1254, +0.0638]` | 0.7591 | 0.2546 | **0.8269** |
| `NCD-NoStability` | 0.8057 | `−0.0303 [-0.1036, +0.0297]` | 0.7701 | 0.2282 | 0.7762 |
| `AB-RAG (Learned)` | 0.7257 | `−0.1103 [-0.2250, +0.0009]` | 0.6288 | 0.2798 | 0.7203 |
| `Axiomatic-UE` | 0.7179 | `−0.1181 [-0.2999, +0.0590]` | 0.7708 | 0.3288 | 0.6976 |
| `Sufficient-Context-Gate` | 0.7086 | `−0.1274 [-0.2794, +0.0170]` | 0.6175 | 0.3104 | 0.7010 |
| `NCD-NoGrounding` | 0.6791 | **`−0.1570 [-0.3417, −0.0092]`** | 0.6924 | 0.3323 | **`0.6014` (`−0.2168`)** |
| `Confidence-Only (exp(-NLL))` | 0.4732 | **`−0.3629 [-0.6278, −0.0995]`** | 0.4597 | 0.4058 | **`0.4353` (`−0.3829`)** |

---

## 5. Answers to RQ1–RQ5 & Falsifiable Hypotheses (H1–H3)

- **RQ1 / H1 (Cross-depth stability beyond token confidence): INCONCLUSIVE — NOT YET PROVEN.**
  - Adding trajectory features gave modest positive point estimates (`+0.0102` AUROC on Flan-T5; `+0.0303` all / `+0.0420` `depth_gt1` on Qwen2.5-1.5B), **but every cluster-bootstrap 95% CI crossed 0** (`[-0.0269, +0.0080]` Flan-T5; `[-0.1447, +0.0280]` Qwen `depth_gt1`). Larger `n_test` is required.
- **RQ2 / H2 (Stability × Grounding / "Parametric Lock-In"): MAJOR CONFOUND DISCOVERED — NOT ESTABLISHED.**
  - Raw `Stable + Ungrounded` looked dramatically worse (`45.2%` error on Flan-T5; `77.8%` on Qwen2.5-1.5B) **largely because `"unknown"` abstentions automatically score `nli_max_entail = 0.0`** (`8/24` on Flan-T5 `depth_idx==1`; **`16/18` (`88.9%`) on Qwen2.5-1.5B!**).
  - After filtering to **non-abstaining answers (`abstained == 0`)**:
    - Flan-T5 (`depth_idx==1`): `Stable + Ungrounded` (`n=16`, error `43.8%`) vs `Stable + Grounded` (`n=70`, error `28.6%`), OR `1.94`, Fisher **`p = 0.248`** (not significant); `nli_false_neg_rate = 58.3%` raw.
    - Flan-T5 **adversarial false-positive grounding**: `Stable + Grounded` (`n=227`) actually contained **`9.7%` unanswerable SQuAD v2 hallucinations** where NLI falsely assigned entailment `>= 0.5`!
    - Qwen2.5-1.5B (`depth_idx==1`, `abstained==0`): only `n=1` `Stable + Ungrounded` remained (`p = 0.231`).
- **RQ3 / H3 (3-Action Adaptive Decision-Making at Matched Cost): PARTIAL / MIXED.**
  - On Flan-T5, `NCD-Gate` tied #1 in F1 (`0.617`) with significant token and uncached-latency reductions vs `AB-RAG-TF`, `AB-RAG (Learned)`, and `Sufficient-Context-Gate`, and `NCD-Gate-3Action` activated cleanly (`1.27 → 1.23` calls, `290 → 272` tok). However, F1 deltas vs baselines were **not significant** (`p_holm=1.0`), zero-NLI baselines (`TopK`, `Confidence-Only`) had lower wall-clock latency, and on `Qwen2.5-1.5B` (`n_test=24`), `Confidence-Only` and `AB-RAG-TF` beat `NCD-Gate` by 1 question (`0.575` vs `0.533`).
- **RQ4 (Conformal Risk Control): MATHEMATICALLY VERIFIED, FINITE-SAMPLE LIMITED.**
  - Cluster-CRC properly honors article-level exchangeability and reduces conditional risk from `0.45–0.50` to `0.27–0.35` on Flan-T5 (`n_cal=48`), while holding empirical marginal risk at `0.145/0.170/0.289` for `alpha=0.15/0.20/0.30` (and `0.111` vs `0.10` due to single-draw fluctuation). At `n_cal=9` (Qwen), `cal_sufficient=False` correctly triggers near-total abstention. Practical deployment requires `n_cal >= 200` clusters.
- **RQ5 (Ablation Validity): MODEL-DEPENDENT.**
  - On **Flan-T5**, token confidence mattered most (`-0.0415` AUROC when removed), while removing grounding had zero drop (`+0.0012`).
  - On **Qwen2.5-1.5B**, **NLI grounding was critical** (`-0.1570` all / `-0.2168` `depth_gt1`, 95% CIs exclude 0!), while raw token confidence alone collapsed (`0.4732` — classic RLHF overconfidence!).
