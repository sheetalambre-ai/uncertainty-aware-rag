# v4d protocol: do the v4 findings hold for other model families and sizes?

Written 2026-12-26 after all v4, v4b and v4c results were seen, and before any v4d answer to a `main` question.
Internal dated plan, not an external registration. Only `pilot` questions are used for smoke tests, and pilot results are never reported as findings.

## Models
| Tag | Model | Family | Status when written |
|---|---|---|---|
| llama32 | Llama-3.2-3B-Instruct | Llama | access granted |
| qwen3 | Qwen3-4B, thinking off | Qwen | open |
| gemma3 | gemma-3-4b-it | Gemma | access granted |
| phi4mini | Phi-4-mini-instruct | Phi | open |
| qwen25new | Qwen2.5-1.5B-Instruct, v4's own weights in this setup | control | open |

Exact revisions: `experiments/v4d_models.py`. The set is fixed here. Models are never added or dropped because of their results.

## Unchanged from v4
The same 1,200 `main` questions, retrieved passages, subsets, orders, prompts, 24/8-token answer limits, parsing, refusal rule, error rule
(token F1 < .5), signals, features, cross-fitting, cluster bootstrap for plain signals (2,000 draws) and ±.03 margin.

## Necessary differences
- **Intervals for contrasts with a fitted regression** (H4, T1, T3 and the equivalence check). v4 fitted once and resampled the finished predictions, which leaves out the uncertainty of fitting.
  v4d refits every regression, with new folds, in each of 2,000 cluster-bootstrap draws. The interval is the estimate -/+ z times the standard deviation of those draws, and p is the matching
  two-sided z-test. H1-H3 and T2 fit nothing and keep v4's percentile interval and p. Chosen on simulated studies with known answers, then checked on new ones (`STATS_VALIDATION_REPORT.md`).
  When v4d is compared with v4, v4's regression contrasts are shown with the same new intervals. The published v4 tables stay as they are.
- **Uncompressed bfloat16 on a Kaggle T4 (16 GB).** This is the precision all four publishers release. It was chosen on pilot answers only, because compression changed
  answers: against bfloat16, 4-bit NF4 changed 8 of 30 Qwen3-4B answers and 8-bit changed 3 of 30. v4 ran its Qwen model in half precision (fp16) on an RTX 3050.
  NLI scoring and all analysis still run in v4's own environment.
- **Control.** `qwen25new` reruns v4's Qwen weights in the new setup. It measures the effect of precision, library and GPU, and is not new evidence.
- **Chat format.** Each model gets its publisher's template with v4's system and user text. Qwen3's thinking mode is off, because reasoning cannot fit in 24
  tokens. Gemma has no system role, so its template places that text in the user turn. Llama's template date is fixed.
- **End of turn.** Phi and Gemma end a turn with a token other than the tokenizer's default; the adapter stops there.
- **Parsing.** Raw text is stored and parsed when scoring. Before v4's parser runs, v4d removes Markdown emphasis, a colon after "the answer is", and a list
  number before yes or no; otherwise `**Yes**` would count as a refusal. The refusal rule is v4's. These rules were fixed before any answer of the new models to a
  main question, and change 4 of 46,800 stored v4 answers. If v4's own parser would read any answer differently, all results are also reported under it (`<tag>-origparse`).
- **Sampling.** Ten T = 1 samples come from one shared prefill. The first three form v4's `sample` signal; all ten form v4c's `sample10` and `se10`.

## Budgets
Generation count is matched (three extra answers per signal). Input tokens and compute are **not** matched and are reported.

## Primary tests, per model, questions the model answered
H1 nested - subset; H2 nested - perm; H3 nested - sample; H4 LR+nested - LR. Two-sided p (bootstrap for H1-H3, z-test for H4; see above). Holm over a fixed family of 16
(four models x four tests). A model that could not be run counts as p = 1, so adding it later can never make an earlier result look stronger.

## Secondary tests, separate Holm family of 12
T1 LR+a1 - LR; T2 nested - sample10; T3 LR+se10+nested - LR+se10.

## Equivalence
LR+nested - LR+a1: 90% CI inside ±.03, per model. The smallest margin that would hold is reported. Non-significant is never read as equivalent.

## Descriptive
Error, refusal and accuracy by dataset; AUROC by dataset and on all questions; policies and token cost as in v4; and seven checks on interpretation:
1. **Ranking quality.** AUROC of nested and a1 on answerable questions with and without gold at rank 1.
2. **Refusal.** The contrasts on questions that every model answered, so that all models are scored on the same items.
3. **Baseline strength.** LR gain against LR AUROC across models (at most six points: no test).
4. **Setup.** v4 Qwen against `qwen25new`: answer match and change in each contrast.
5. **What the random-subset control tests** (added after the audit). Nested - subset, split by whether the random subsets contain the top passage never, sometimes or always.
   In v4 this gap fell from +.120 to +.035 (flan) and from +.171 to .000 (Qwen). The "always" group is judged by this rule, per model:
   - **near zero**: the 90% interval of the gap lies inside ±.03. H1 is then described as an effect of including the top passage and not as an effect of depth, whatever its overall p-value.
   - **beyond the margin**: the 90% interval lies entirely above +.03 (or below -.03). The gap is then said to remain when the top passage is always included.
   - **unresolved**: anything else. The paper then says that this study cannot tell the two explanations apart. It claims neither, and a wide interval is never read as "near zero".

   *Why .03.* AUROC is the chance that a wrong answer gets a higher score than a right one, so .03 means 3 more correctly ordered pairs in 100. The usable range runs from .5 (guessing) to 1, so
   .03 is 6% of it. A smaller gain would hardly repay three extra model calls per question. It is also the only margin this project has: `V4_PROTOCOL.md` fixed ±.03 for "practically equivalent" on
   2026-12-25, before any v4 result, and a second margin chosen now, after the v4 gaps above were seen, could be tuned to them. A 90% interval means at most a 5% risk of each wrong statement.
   *Its limits.* About 200 of the 1,200 questions are in this group, fewer after refusals, so "unresolved" is the likely outcome even if the true gap is zero (rates: `STATS_VALIDATION_REPORT.md`). In this group the one-passage
   prompts are identical, which shrinks the gap by up to a third by construction, so this split is evidence and not a test.
6. **Without BoolQ** (added after the audit). All planned contrasts on SQuAD and HotpotQA only, and each model's share of "yes" answers. v4's Qwen said "yes" to 266 of the 276 BoolQ
   questions it answered, so error detection there is close to guessing which gold answers are "no". A finding that changes sign without BoolQ is not called general.

7. **Answers cut off by the token limit** (added 2026-12-27). An answer is cut off if it used all 24 (yes/no: 8) tokens without ending its turn. The primary error label does not change. Counts and
   percentages are reported by model and dataset, split into right, wrong and refused, with the wrong cut-off answers that already contain a gold answer, and all planned contrasts are repeated
   without questions whose main answer was cut off. A finding that changes sign there is reported as depending on the limit.

## How the question will be decided
A v4 finding **generalises across these models** only if its sign agrees in every new model and it is significant after Holm in most (at least three of four, or
all of those run if fewer than four). It is **model-dependent** if new models disagree in sign with intervals excluding zero, or if only some are significant.
Otherwise it is **inconclusive**. In all cases the claim is limited to these three datasets and this retrieval setup.
All results are reported whatever their direction. Departures go in `EXPERIMENT_LOG.md`.

## Amendments before the lock
2026-12-26: Kaggle GPUs and bf16 replaced 8-bit on the laptop. After `AUDIT_V4D_PREKAGGLE.md`: the parsing rules, checks 5 and 6. No main question had been answered by a new model.
2026-12-27: refitted intervals for regression contrasts, the ±.03 rule in check 5, and check 7 (cut-off answers). No main question had been answered by a new model.
Main questions open only when `experiments/v4d_lock.py write` has hashed this file, the code and the questions.
