# v4c protocol: weaker retrieval and a stronger sampling baseline

Written 2026-12-26 after all v4 and v4b results were seen, and before any v4c answer was generated.
Internal dated plan, not an external registration. Only gold-passage recall was looked at when choosing
the retriever.

## W. Weaker retrieval
Same 1,200 `main` questions, prompts, models, subsets, orders and scoring as v4. Only the passages change:
BM25 (k1 = 1.5, b = .75), no reranker, over a larger pool: validation passages plus the training passages of the
same dataset (for HotpotQA, those of the first 20,000 training questions). Any-gold recall at rank 1 falls from
.880/.845/.785 to about .67/.53/.71 (SQuAD v2 / BoolQ / HotpotQA). BM25 scores replace reranker scores in the
single-depth features. The change is a bundle (retriever, reranker and pool), so an effect cannot be assigned to one of them.

Tests, per model, on questions where a6 is not a refusal; statistic, bootstrap and cross-fitting as in v4:
- W1 nested - subset; W2 nested - perm; W3 nested - sample; W4 LR+nested - LR; W5 LR+a1 - LR.
  Two-sided bootstrap p, Holm over 10 tests.
- W6 equivalence: LR+nested - LR+a1 has a 90% CI inside +/-.03, judged per model.
Descriptive: change in each contrast from strong to weak retrieval (clusters resampled jointly); AUROC of a1
split by whether gold is at rank 1.

## S. Stronger sampling baseline
On the original v4 prompts (strong retrieval, 1,200 `main` questions): ten new samples at T = 1.
- `sample10`: mean token-F1 disagreement of a6 with the ten samples.
- `se10`: discrete semantic entropy of the ten samples; answers are merged when a DeBERTa NLI model gives
  entailment as the top label in both directions, greedily against the first member of each cluster, as in Kuhn et al.
  Refusals form one cluster. The hypothesis format is the project's question-plus-answer template.
Tests per model: S1 nested - sample10; S2 nested - se10; S3 LR+se10+nested - LR+se10. Holm over 6 tests.
Nested uses 3 extra calls and these use 10, so the comparison favours sampling.

## Margin sensitivity
For every equivalence claim, report the smallest symmetric margin at which it would hold (largest absolute 90% limit).

## Rules
All results are reported whatever their direction. Departures go in `EXPERIMENT_LOG.md`.
