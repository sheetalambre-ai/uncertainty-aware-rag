# Results

All verified findings in one place. The tables are filled from the files in `analysis/` by `experiments/make_results.py`, and CI fails if they disagree.

- **AUROC** is the chance that a wrong answer gets a higher risk score than a right one: .5 is guessing. It is computed within each dataset and then averaged.
- Values in brackets are 95% intervals that resample articles, passages or questions. **Bold** contrasts are significant after Holm correction.
- "Equivalent" means that the 90% interval lies inside ±.03, a margin fixed before the main study. "Not significant" on its own is never read as "no difference".
- "Single-depth scores" combines token confidence, entailment and reranker scores of the six-passage answer in a logistic regression.

## Status of every study

| Study | Type | Questions x models | Status |
|---|---|---|---|
| v4 main | Planned (confirmatory) | 1,200 x 2 | Complete |
| v4b unused questions | Planned (confirmatory) | 600 x 2 | Complete |
| v4c weaker retrieval | Planned, on the main questions | 1,200 x 2 | Complete |
| v4c ten samples | Planned, on the main questions | 1,200 x 2 | Complete |
| v4e anchored control | Planned, on known questions | 1,800 x 2 | **Running**, no result yet |
| Robustness checks | **Exploratory** | 1,800 x 2 | Complete |
| v4d larger models | Planned | 1,200 x 4 | **Not run**: 12 pilot questions only |
| v0.2 to v0.3.1 pilots, UABA prototype | Superseded | | Withdrawn, see [`legacy/`](../legacy/README.md) |

## 1. Does agreement across depths detect wrong answers? (v4)

<!-- table:main -->
| | Contrast | flan-t5-base | Holm p | Qwen2.5-1.5B | Holm p |
|---|---|---|---|---|---|
| H1 | depths 1, 2, 4 − random subsets | **+.132 [+.090, +.172]** | .008 | **+.113 [+.069, +.158]** | .008 |
| H2 | depths 1, 2, 4 − reordered passages | **+.075 [+.045, +.107]** | .008 | **+.057 [+.016, +.096]** | .021 |
| H3 | depths 1, 2, 4 − 3 samples | +.015 [−.022, +.053] | .408 | **+.065 [+.025, +.104]** | .010 |
| H4 | single-depth + depths − single-depth scores | **+.020 [+.003, +.036]** | .036 | **+.040 [+.012, +.067]** | .019 |
<!-- end -->

Yes, on both models, against controls with the same number of extra generations. Against three random samples it is better on Qwen only.
Adding it to single-depth scores gives a small gain.

## 2. Is one extra answer enough? (v4b, unused questions)

<!-- table:confirm -->
| | Contrast | flan-t5-base | Holm p | Qwen2.5-1.5B | Holm p |
|---|---|---|---|---|---|
| C1 | top passage − 1 sample | +.006 [−.047, +.060] | .857 | **+.097 [+.042, +.154]** | .004 |
| C2 | single-depth + top passage − single-depth scores | +.016 [−.007, +.038] | .351 | +.038 [+.004, +.072] | .086 |
| C3 | single-depth + depths − single-depth + top passage | +.008 [−.008, +.023] | equivalent | +.003 [−.016, +.023] | equivalent |
<!-- end -->

- **C3:** checking against the top passage alone is equivalent to using all three depths, once combined with the other scores.
- **C2 is a negative result:** on unused questions, the top-passage check was *not shown* to improve on single-depth scores after correction.

## 3. Does the ranking below the top passage matter? (v4e)

Not known yet: the planned experiment is running ([plan](../experiments/V4E_PROTOCOL.md)). Random subsets often leave out the top passage, so section 1 cannot
separate keeping that passage from following the ranking below it.

## 4. Is the signal specific to retrieval depth? (exploratory)

The comparison answer here comes from the *other* model, reading the same six passages.

<!-- table:other_model -->
| | flan-t5-base | Qwen2.5-1.5B |
|---|---|---|
| depths 1, 2, 4 | .661 [.637, .685] | .699 [.670, .727] |
| top passage | .632 [.608, .655] | .675 [.650, .702] |
| other model | .654 [.629, .679] | .741 [.714, .766] |
| 3 samples | .649 [.625, .674] | .627 [.597, .656] |
| other model - top passage | +.022 [−.011, +.055] | +.065 [+.034, +.098] |
| other model - depths 1, 2, 4 | −.007 [−.040, +.025] | +.042 [+.011, +.075] |
<!-- end -->

Added to single-depth scores on the main questions, difference in AUROC:

<!-- table:other_model_combined -->
| | flan-t5-base | Qwen2.5-1.5B |
|---|---|---|
| + other model vs single-depth | +.006 [−.006, +.018] | +.064 [+.032, +.096] |
| + other model vs + top passage | −.018 [−.038, +.003] | +.023 [−.012, +.058] |
| + top passage + other model vs + top passage | +.004 [−.005, +.013] | +.047 [+.021, +.073] |
| + top passage + other model vs + other model | +.021 [+.005, +.038] | +.025 [+.005, +.044] |
<!-- end -->

- **A second model is a strong baseline.** For Qwen, one flan-t5 answer detects errors better than all three depths. For flan-t5 the difference is unresolved.
- **The top-passage check still adds information** beyond the other model's answer, on both models.
- flan-t5 is the more accurate of the two on these questions, which may explain why it helps Qwen more than the reverse. Two models cannot settle that.

## 5. With weaker retrieval (v4c, BM25 only)

<!-- table:weak -->
| | Contrast | flan-t5-base | Holm p | Qwen2.5-1.5B | Holm p |
|---|---|---|---|---|---|
| W1 | depths 1, 2, 4 − random subsets | **+.069 [+.025, +.114]** | .010 | +.064 [+.017, +.110] | .054 |
| W2 | depths 1, 2, 4 − reordered passages | +.029 [−.008, +.065] | .468 | +.048 [+.009, +.086] | .107 |
| W3 | depths 1, 2, 4 − 3 samples | +.024 [−.011, +.060] | .468 | +.058 [+.017, +.099] | .084 |
| W4 | single-depth + depths − single-depth scores | +.010 [−.003, +.023] | .468 | +.035 [+.009, +.061] | .063 |
| W5 | single-depth + top passage − single-depth scores | +.003 [−.007, +.013] | .523 | +.030 [+.005, +.055] | .107 |
| W6 | single-depth + depths − single-depth + top passage | +.007 [−.001, +.015] | equivalent | +.005 [−.010, +.020] | equivalent |
<!-- end -->

The advantage over random subsets shrinks and stays significant on flan-t5 only. The equivalence of one check and three depths holds.
This change replaces the retriever, the reranker and the passage pool together, so the effect cannot be assigned to one of them.

## 6. Against ten samples (v4c)

<!-- table:samples10 -->
| | Contrast | flan-t5-base | Holm p | Qwen2.5-1.5B | Holm p |
|---|---|---|---|---|---|
| S1 | depths 1, 2, 4 − 10 samples | −.046 [−.080, −.012] | .060 | +.020 [−.016, +.056] | .486 |
| S2 | depths 1, 2, 4 − semantic entropy of 10 samples | −.034 [−.069, −.000] | .144 | +.024 [−.014, +.061] | .486 |
| S3 | single-depth + entropy + depths − single-depth + entropy | +.019 [+.003, +.035] | .074 | +.029 [+.006, +.052] | .062 |
<!-- end -->

Nothing is significant after correction. Whether depth agreement adds to ten samples is unresolved.

## 7. Practical value on unused questions (exploratory)

Error rate when only the safest half of the answers is kept, then the change against single-depth scores. Regressions are fitted on the main questions.

<!-- table:coverage -->
| | flan-t5-base | Qwen2.5-1.5B |
|---|---|---|
| single-depth | .236 | .295 |
| + top passage | .217 | .254 |
| + depths 1, 2, 4 | .213 | .268 |
| + other model | .210 | .237 |
| + top passage + other model | .202 | .237 |
| + top passage vs single-depth | −.019 [−.043, +.019] | −.040 [−.074, +.002] |
| + depths 1, 2, 4 vs single-depth | −.022 [−.049, +.008] | −.027 [−.067, +.004] |
| + other model vs single-depth | −.026 [−.050, +.008] | −.058 [−.101, −.009] |
| + top passage + other model vs single-depth | −.034 [−.059, +.004] | −.058 [−.100, −.014] |
<!-- end -->

Without selection the error rates are 42.3% (flan-t5) and 49.1% (Qwen). Single-depth scores already bring most of the reduction. Only the variants with the other
model, on Qwen, have an interval that excludes zero.

Calibration error (mean gap between predicted and observed error rate in ten equal bins; 0 is perfect):

<!-- table:calibration -->
| | flan-t5-base | Qwen2.5-1.5B |
|---|---|---|
| single-depth | .031 | .068 |
| + top passage | .039 | .067 |
| + depths 1, 2, 4 | .053 | .056 |
| + other model | .043 | .028 |
| + top passage + other model | .054 | .046 |
<!-- end -->

No variant is consistently better calibrated. With 448 to 534 answers, some gap is expected from chance alone.

## Negative and inconclusive findings

- The top-passage check does not improve significantly on single-depth scores on unused questions (C2).
- Depth agreement is not shown to beat ordinary sampling on flan-t5 (H3), nor ten samples on either model (S1 to S3).
- Adding agreement to a rule that decides when to stop retrieving changed mean F1 by less than .004 at every threshold (descriptive, `analysis/v4/main_policy.csv`).
- With weaker retrieval most advantages are no longer significant (W2 to W5).
- Five secondary findings lost significance when intervals were corrected ([report](STATS_VALIDATION_REPORT.md)).

## How the numbers were checked

| Check | Result |
|---|---|
| Raw files | 7,200 rows for v4, v4b and v4c: complete, unique, no blank answers, no truncated prompts, recorded hashes match |
| Signals recomputed from raw answers with separate code (only the refusal rule is shared) | Largest AUROC difference 2.2e-16 |
| Headline results recomputed from the published scores | All 10 match; runs in CI |
| Interval method on simulated studies with known answers | Coverage 94.2% to 100% for a 95% target |
| Error labels against human judgement, 170 answers, one annotator who is not independent of the project | 18 of 120 "errors" were judged right, 4 of 50 "successes" judged wrong |
