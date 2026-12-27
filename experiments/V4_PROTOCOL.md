# v4 protocol: is cross-depth answer stability more than a perturbation check?

Written 2026-12-25, before any `main`-split generation existed. This is an internal, dated analysis
plan, **not** an external pre-registration. The author had already seen the v0.2-v0.3.1 results and
12-27 `pilot` questions per model (used only for speed, memory and output format).

## Question
Earlier versions claimed that how an answer changes over nested retrieval prefixes C1 < C2 < C4 < C6
is a useful error signal. Any extra generation gives a consistency signal, so the claim needs
controls that spend the same number of generations without following the retrieval ranking.

## Design
- Datasets: SQuAD v2 (half unanswerable), BoolQ, HotpotQA fullwiki (yes/no golds excluded, because
  picking a yes/no prompt from the gold label leaks it). 400 `main` questions each (first 400 in the
  fixed order of `results/v4/questions.jsonl`). 30 further `pilot` questions each never enter results.
- Retrieval: whole-corpus dense top 50, cross-encoder top 6. No gold passage is injected.
  No prompt is trimmed; passages are capped at 220 words.
- Models: flan-t5-base (fp32), Qwen2.5-1.5B-Instruct (fp16). Greedy, no repetition penalty.
- Target: the greedy answer from all six passages, a6. Each signal compares a6 with three answers:

| Signal | Three comparison answers | Isolates |
|---|---|---|
| nested | top-1, top-2, top-4 prefixes | the proposed signal |
| subset | random nested subsets of size 1, 2, 4, in rank order | same sizes, ignores rank |
| perm | three random orders of the same six passages | order only, evidence fixed |
| sample | three samples at T = 1, same prompt | decoding noise only |

- Risk score: 1 - mean agreement (token F1; two abstentions agree; abstention vs answer = 0).
- Error: official-normalisation token F1 of a6 < 0.5. Any answer to an unanswerable question is an error.

## Primary analysis
Population: questions where a6 is not an abstention. Statistic: AUROC computed inside each dataset,
then averaged. Uncertainty: paired cluster bootstrap within dataset (article for SQuAD, passage for
BoolQ, question for HotpotQA), 2,000 draws; two-sided bootstrap p; Holm over all 8 tests.

For each model:
- H1 nested - subset; H2 nested - perm; H3 nested - sample.
- H4 logistic(single-depth + nested) - logistic(single-depth), 5-fold cross-fitted by cluster.
  Single-depth features: token confidence at a6, reranker scores, NLI over the six passages.

A contrast is called "practically equivalent" only if its 90% CI lies inside +/-0.03. Otherwise a
non-significant contrast is "inconclusive", not "no effect".

## Secondary (descriptive, no significance claims)
All questions including abstentions; per dataset; exact-match agreement; last step only (a4 vs a6);
H4 with each control; token cost per signal; F1 at each fixed depth and per-question oracle;
stopping policies (fixed k, a TASR-style repeat-and-margin rule, a cross-fitted risk gate);
why nested answers disagree (gold evidence arriving late versus not).

## Rules
All results are reported whatever their direction. Any departure is listed in `EXPERIMENT_LOG.md`.
