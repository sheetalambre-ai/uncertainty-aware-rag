# v4b confirmation protocol: is one top-1 call enough?

Written 2026-12-25 after the v4 `main` results and the post hoc checks in `v4_explore.py` were seen,
and before any generation for the questions below. Internal dated plan, not an external registration.

## Why
Post hoc, one comparison answer generated from the top-ranked passage alone (a1) carried nearly all of
the nested signal. That was found by looking, so it is tested here on questions never used before.

## Data
The last 200 `main` questions per dataset in `results/v4/questions.jsonl` (600 in total), same models,
prompts, conditions and code. Limits: the SQuAD v2 questions come from the same 35 articles as before,
and corpora and retriever are unchanged, so this confirms on new questions, not on new domains.

## Tests
Population: a6 is not an abstention. Statistic, error definition and bootstrap as in `V4_PROTOCOL.md`.
Combined models are fitted on the first-study rows only, excluding any row that shares a cluster with
the question being scored.

- C1 (superiority): disagreement of a6 with a1 has higher AUROC than disagreement with one T = 1 sample
  (`sample_0`). Both cost one extra call.
- C2 (superiority): logistic(single-depth + a1) beats logistic(single-depth).
- C3 (equivalence): logistic(single-depth + nested) - logistic(single-depth + a1) has a 90% CI inside
  +/-0.03, judged separately for each model.

C1 and C2 on two models: two-sided bootstrap p, Holm over 4 tests. H1-H4 are also re-estimated
with the original procedure and reported without significance claims.
All results are reported whatever their direction.
