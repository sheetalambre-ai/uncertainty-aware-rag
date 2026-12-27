# v4e protocol: does rank order matter once the top passage is kept?

Written 2026-12-27, after all v4, v4b and v4c results were seen and before any answer to an anchored prompt was generated.
Internal dated plan, not an external registration.

## Research question
In v4, nested agreement (top 1, 2 and 4 passages) detected wrong answers better than random subsets of the same sizes (H1).
The random subsets often left out the top passage, so H1 mixes two explanations: *keeping the top passage* and *following the
retrieval ranking below it*. v4e separates them with a control that always keeps the top passage.

## Hypothesis
Following the ranking below the top passage adds less than .03 AUROC. This would be **falsified** by a gap between nested and
anchored agreement that is significantly above zero with a 90% interval not inside +/-.03.

## Design
- Questions, passages, prompts, models, decoding, error label and population: as in `V4_PROTOCOL.md`. All 1,800 non-pilot questions
  (1,200 `main`, 600 `confirm`) are used. Their earlier answers have been analysed before, so this is a new control on known
  questions, not a replication on new ones.
- Anchored signal: 1 - mean agreement of a6 with three answers, from passage sets {1}, {1, r}, {1, r, s, t} in rank order.
  r, s, t are drawn at random from ranks 2-6, seeded per question. The two larger sets are nested in each other, as in v4.
  Draws where a set equals the nested prefix (r = 2, or {r, s, t} = {2, 3, 4}) are redrawn: they would make the two signals
  identical and pull the result towards the hypothesis.
- The one-passage answer is shared by both signals. Two new generations per question and model.
- Seed 20261227.

## Tests
AUROC averaged over datasets, paired cluster bootstrap, 2,000 draws, as in v4.

| Test | Contrast | Decision |
|---|---|---|
| E1 | nested - anchored | two-sided; also equivalence within +/-.03 (90% interval) |
| E2 | logistic(single-depth + nested) - logistic(single-depth + anchored) | equivalence within +/-.03 only |
| E3 | anchored - random subset | two-sided |

- Holm over the four two-sided tests (E1 and E3, two models). E2 intervals refit every regression in each draw (`v4d_stats.py`).
- Conclusions are drawn per model. "Not significant" is reported as inconclusive unless the equivalence rule is met.
- Descriptive only: each size alone, `main` and `confirm` separately, each dataset, accuracy of the comparison answers.

## Validity checks
1. Before the run, the 90 pilot questions' nested answers are regenerated and compared with the stored ones, to detect a changed environment.
2. Every row must hold both new answers, with no truncated prompt.
3. The analysis must give exactly zero for E1 when the nested answers are used in place of the anchored ones, and must
   reproduce the published H1 estimates when the subset answers are used on the `main` questions.

## Cost
2 prompts x 1,800 questions x 2 models: about 40 minutes on the RTX 3050 (6 GB). Resumable after an interruption.

## Rules
All results are reported whatever their direction. Departures are listed in `docs/EXPERIMENT_LOG.md`.
