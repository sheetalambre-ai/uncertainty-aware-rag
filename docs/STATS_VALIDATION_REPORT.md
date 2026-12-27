# v4d statistics: what changed, why, and whether it works

2026-12-27. No model was run for this report, nothing was uploaded, and the full experiment was not started.
"v4" is the published-style original study; "v4d" is the planned extension to other models.

## Verdict

**The analysis code is ready for an independent review. It is not ready to launch.** The protocol is unlocked, and nobody but its author and the AI assistant has checked it.

**One result affects the paper.** With corrected intervals the main planned v4 findings hold, but five secondary findings are no longer significant after correction, and two equivalence statements change.
See "Effect on the original results".

## What changed

| | Old behaviour | New behaviour | Why |
|---|---|---|---|
| 1. Intervals for regression contrasts | Regression fitted once; its finished predictions resampled; percentile interval | Regression refitted, with new folds, in each of 2,000 cluster-bootstrap draws; estimate -/+ z x SD of the draws; matching z-test | The old way treats the fitted coefficients and the fold split as known, so it leaves out part of the sampling error |
| 2. "Near zero" in protocol check 5 | No number given | 90% interval inside ±.03: near zero. Entirely outside: beyond the margin. Otherwise: unresolved | A judgement made after seeing results could go either way |
| 3. Answers cut off by the token limit | Counted as ordinary answers | Detected, reported by model and dataset in six outcomes; contrasts repeated without them | A cut-off answer is not the same as a wrong one |
| 4. Validation | None with known answers | 14 simulated settings, 16-test false-positive check, and a run from raw text to final tables | To show that the analysis finds what is there and nothing else |

The interval is centred on the estimate, not a percentile interval, because refitted draws contain repeated questions and shift upward. No fixed inflation factor is used.
Contrasts that fit nothing (H1, H2, H3, T2) keep v4's exact intervals: they are identical to the last digit.

**Why .03.** AUROC is the chance that a wrong answer scores above a right one, so .03 is 3 more correctly ordered pairs in 100. It is also the only margin the project had: `V4_PROTOCOL.md` fixed it on
2026-12-25, before the v4 results. However, the rule was applied to this check after v4's values for it had been seen. Full reasoning: `experiments/V4D_PROTOCOL.md`, check 5.

## Do the intervals work?

240 simulated studies per setting, on seeds not used to choose the method; 150 draws each. Target coverage 95%.

| Regression contrast (H4) | Old | New |
|---|---|---|
| Coverage, range over 14 settings | 82.9% to 96.7% | 94.2% to 100% |
| No real effect: interval excludes zero (5 settings) | 8.8% to 16.3% | 0% to 0.8% |
| Small effect (+.018, 1,200 questions): effect detected | 79% | 58% |
| Small effect (+.018, 450 questions): effect detected | 32% | 5% |
| Large effects: effect detected | 100% | 100% |

Average H4 estimates were within .002 of the true value in every setting, and H1 estimates within .006, so effects are recovered without visible bias.

*Correction to the earlier audit.* "26-31% too narrow" compared the old method with refitting, not with the true spread. Against the true spread, the shortfall ran from none to about 28%, depending on the setting.

**The price is power.** With no real effect the new interval is about twice as wide as needed, and small real gains are missed more often. A non-significant H4 must not be read as "no gain".

**Contrasts without fitting** (H1): false positives looked slightly high (5.8% to 8.3%) in these runs. That came from using 150 draws: over 2,000 studies per setting with the real 2,000 draws, they are 4.8% to 5.9%.

**All 16 planned tests together, after Holm.** No effect anywhere: any false finding in 4.5% of 400 simulated families. Signals useful but equally good: any false H1-H3 finding in 4.0% of 200, and H4 found every time.

**Raw text to final tables.** For five invented models, every planted answer, refusal and cut-off was recovered. The model with no effect gave no significant finding; the two planned models with a nested advantage gave all four;
the model with equal signals gave H4 only. The entailment scores were invented and semantic entropy used exact matching, so those two neural steps are not covered.

## Does the near-zero rule work?

With the true gap exactly at the margin, where any verdict but "unresolved" is wrong, the rule gave a wrong verdict in at most 5.3% of 1,000 studies per direction (target 5%).

| True gap | About 200 questions (this study) | About 1,600 questions |
|---|---|---|
| 0 | 97% unresolved, 0% near zero | 73% unresolved, 27% near zero |
| +.05 | 89% unresolved, 11% beyond | 67% unresolved, 34% beyond |
| +.14 | 11% unresolved, 89% beyond | 100% beyond |

**The rule is safe but weak: at this study's size it almost cannot return "near zero".** Real intervals are narrower than the simulated ones (half-width .027 for flan-t5 and .033 for Qwen, against .07) but
still about as wide as the margin. Applied to v4, both models are "unresolved" (flan-t5 [+.011, +.065], Qwen [-.034, +.032]). The study will probably not settle whether the depth advantage is only the top passage.
I did not loosen the margin to change that.

## Cut-off answers in the original data

| Model | Dataset | Cut off | Share of wrong answers cut off |
|---|---|---|---|
| flan-t5 | all 1,200 | 12 (1.0%) | 2.3% |
| | SQuAD v2 / HotpotQA / BoolQ | 7 (1.8%) / 5 (1.3%) / 0 | 3.4% / 2.8% / 0 |
| Qwen | all 1,200 | 47 (3.9%) | 8.9% |
| | SQuAD v2 / HotpotQA / BoolQ | 37 (9.3%) / 10 (2.5%) / 0 | 14.9% / 5.9% / 0 |

Ten of Qwen's 39 wrong cut-off answers already contain a gold answer. Without cut-off answers no H1-H4 contrast changes sign and all keep the same side of zero. v4 did not record cut-offs for its random samples; v4d will.

## Effect on the original results

The v4 result files are unchanged. The paper was updated with these numbers later the same day; its earlier version is in `archive/paper_v4_before_corrected_intervals/`.

| Claim | Published Holm p | Corrected Holm p | Status |
|---|---|---|---|
| H4, flan-t5 (+.020) | .008 | .036 | holds |
| H4, Qwen (+.040) | .008 | .019 | holds |
| H1-H3, both models | | | same conclusions |
| W4, Qwen, weaker retrieval: nested adds to LR (+.035) | .010 | .063 | **no longer significant** |
| W5, Qwen, weaker retrieval: top-1 call adds to LR (+.030) | .032 | .107 | **no longer significant** |
| W1, Qwen, weaker retrieval: nested beats subsets (+.064) | .042 | .054 | **no longer significant** |
| S3, nested adds to ten samples: flan-t5 (+.019), Qwen (+.029) | .010, .006 | .074, .062 | **no longer significant** |
| S1, flan-t5: ten samples beat nested (-.046) | .040 | .060 | **no longer significant** |

That is five claims, one of them on two models. W1 and S1 change only because Holm's correction depends on the other tests in the family. Their own intervals, and those of W4, W5 and S3, still exclude zero before correction.
The new method is conservative, so these effects are weaker evidence than stated, not shown to be absent.

Equivalence:
- One top-passage call against the full trajectory, within ±.03: **holds** in all six comparisons. On the confirmation questions the smallest margin rises from ±.0195 to ±.021, so "would survive a margin of ±.02" is no longer true.
- "The H4 gain on flan-t5 is inside our ±.03 margin": **no longer true** (90% interval +.006 to +.034).
- Counting refusals too, Qwen's H4 (+.012) no longer has an interval above zero.

The paper's remaining regression intervals (change between retrievals, exploratory table, two post hoc checks) were recomputed for the update by `v4_corrected.py`. Two more intervals then include zero on flan-t5: W6, and nested added to a model with top-1 confidence.

## Tests and data safety

- 92 of 92 tests pass; 18 are new and cover each correction.
- All 299 files in `results/`, `analysis/` and `paper/` that existed before the change matched their checksums before the paper was updated (`archive/v4d_before_stats_fix/SHA256_before.txt`). New output is in `analysis/v4d_checked/` and `results/v4d_sim/`.
- The old code and protocol are in `archive/v4d_before_stats_fix/`.
- Rerun everything: `sh experiments/v4d_sim_all.sh`, then `v4d_sim_e2e.py check`, `v4d_sim_edge.py` and `v4d_recheck_v4.py`. Finished parts are skipped.

## Remaining limitations

1. The same settings, with different random studies, were used to choose and to check the interval method. Real data may differ from all of them.
2. With 240 studies, a coverage figure is uncertain by about ±3 points.
3. SQuAD v2 has only 35 articles, so its share of every cluster interval stays approximate.
4. The confirmation-set recheck needed its own procedure (it also resamples the training study); that one was not tested by simulation.
5. The first 12 Kaggle pilot rows per model lack the per-sample cut-off field. They are pilot data and are not analysed.
6. The simulations test the statistics, not whether token F1 is a good error label.

## Before launch

1. Independent review of the protocol and of `v4d_stats.py`, `v4d_analyze.py`, `v4d_truncation.py` and the simulator.
2. Decide whether to launch at all. The expected answer is weak: it would mostly repeat known results and probably leave the top-passage question open.
3. Time half precision on Kaggle: the present estimate is 30-35 GPU hours against a 30-hour weekly limit.
4. Lock the protocol, then launch.
