# v4 audit: what is wrong with the v0.2-v0.3.1 evidence, and what changed

Date: 2026-12-25. The code as it stood before this audit is in `archive/v0.3.1_snapshot/`. All earlier
files in `results/`, `analysis/`, `plots/` and `paper/main.tex` are untouched.

**Bottom line.** The saved numbers are arithmetically correct (3,384 rows recomputed, F1 error at most
1.1e-16), but they do not support the claim that cross-depth stability is a useful signal, and they do
not refute it either. The test was confounded. v4 repeats it with controls.

## 1. Confounds in the saved runs
Order: flan s123, flan s2026, flan s42, qwen s42, flan pilot_v2, qwen pilot_v2.
Reproduce with `python experiments/audit_saved_runs.py` (output: `analysis/v4/audit_saved_runs.csv`).

| Finding | Evidence | Consequence |
|---|---|---|
| The token budget made neighbouring depths identical | Last-step prompts identical for 78 / 80 / 82 / 13 / 86 / 17% of test questions | "Stable" often meant the same prompt was run twice |
| NLI only read the first two passages | Entailment change is exactly 0 for every repeated non-abstaining answer beyond k=2 | The evidence-gain signal could not work past k=2 |
| Depth could barely matter | Any-gold recall from k=1 to k max rose by 0.00-0.07; F1 varied with depth on 8-28% of questions | Stopping policies had almost nothing to gain |
| Tiny test sets | 24-120 test questions per run | Differences below about 0.1 AUROC cannot be resolved |

## 2. Implementation bugs
| Bug | Effect | Status |
|---|---|---|
| Token confidence read from post-processed scores; Qwen2.5 ships `repetition_penalty` 1.1 | Qwen NLL, entropy and margin were not model probabilities, and copying from context was penalised | Fixed: raw logits, penalty 1.0, new cache key |
| `config.repetition_penalty` was never used | Misleading config | Removed |
| T5 loaded in fp16 on CUDA; NaN logits silently became 0 | Possible silent corruption on GPU (saved runs were CPU fp32, so unaffected) | Fixed: fp32, NaN raises |
| NLI and chunk conflict used `docs[:2]` | See above | Fixed: every passage |
| `selective_risk_control_threshold` scanned all thresholds but corrected by log2(n) | The stated guarantee was invalid | Fixed: Bonferroni over n |
| Boolean parsing used `startswith("no")` | "Not enough information" became "no" | Fixed: whole first word |
| Prefill built logits for every position | Out of memory on a 6 GB GPU | Fixed: last position only |
| Reproducibility test cleared the environment | Failed on Windows | Fixed |

## 3. Validity problems left in the old pipeline (documented, avoided in v4)
- **Baselines are not the published methods.** `AB-RAG-TF` averages token uncertainty, NLI and rerank
  entropy equally. [AB-RAG](https://arxiv.org/abs/2606.29090) uses 0.7 x mean token probability +
  0.05 x embedding similarity + 0.25 x variance of rerank scores. Statements that a method "beats" or
  "loses to AB-RAG" are unsupported. The other re-created baselines were not checked line by line.
- **HotpotQA yes/no items** mostly got the span prompt (405 of 458 in validation), and 65 span items got
  the yes/no prompt, which guarantees F1 = 0. v4 drops yes/no golds.
- **HotpotQA multihop** came from the train split, which instruction-tuned models may have seen.
- **Closed pools of 10-12 passages** with gold injected are much easier than corpus retrieval.
- **The corruption test** swapped gold for off-topic text, so it measured topic mismatch.
- **Normalisation** differs from official SQuAD (punctuation became spaces). Kept, so that old rows
  still verify; v4 uses the official rule.
- **SQuAD v2 validation has 35 articles**, which limits every cluster-level claim.

## 4. Claims in `paper/main.tex` that should not be published
- "Pre-Registered" hypotheses: no registration was found.
- Any comparison with AB-RAG (above), and the corruption results as evidence of hallucination detection.
- H1 in either direction, because of the confounds in section 1.
- "`PYTHONHASHSEED` does not affect built-in `hash()`": false for strings; it is what controls it.
- Appendix commands use `--results-dir`; `run_nested_benchmark.py` accepts `--output-dir`.
- Novelty of nested expansion with answer repetition: [TASR](https://arxiv.org/abs/2606.13814) (June 2026)
  already uses a fixed query, top-r passages at round r, and stops when the answer repeats with
  sufficient margin.

## 5. Where a defensible contribution remains
TASR reports fixed-k baselines, but no reordering or resampling control was found in what was read
(about 60% of its text verbatim, the rest summarised). [Stable-RAG](https://arxiv.org/abs/2601.02993)
varies order at fixed k and [R2C](https://arxiv.org/abs/2510.11483) perturbs reasoning steps; neither
abstract describes varying k. [Ansari and Agrahari](https://arxiv.org/abs/2610.22615) vary k but study perplexity, not
answer change. So the open question is: **at equal generation count, does following the retrieval
ranking give a better error signal than any other perturbation?** `experiments/V4_PROTOCOL.md` tests it. The result: yes, against
random subsets and reordering on both models; against resampling on Qwen only. See [the roadmap](history/ROADMAP_V4.md) and `paper/v4/main.tex`.
