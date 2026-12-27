# Research roadmap

Planned work, in priority order. Finished studies are in [RESULTS.md](RESULTS.md). Times are for one RTX 3050 (6 GB), scaled from earlier runs, unless stated.

## Known weaknesses

| Weakness | Why it matters | Addressed by |
|---|---|---|
| The other-model comparison was found by looking at data already used | It may be overstated | Experiment 1 |
| Two small models | Nothing shows that the findings carry over to larger ones | Experiment 2 |
| Three datasets; SQuAD v2 has only 35 articles | Its intervals are approximate and new articles are untested | Experiments 1 and 3 |
| Error label is token F1 below .5 | Some right answers count as wrong (18 of 120 sampled errors) | Experiment 4 |
| One human annotator, not independent of the project | Label noise cannot be separated from annotator bias | Experiment 4 |
| Qwen answers yes to nearly all BoolQ questions | Agreement on BoolQ partly measures that habit | Experiment 1 reports every dataset separately |
| Refusals are detected by fixed phrases | A few are missed | Experiment 4 samples refusals too |
| Weaker retrieval changed retriever, reranker and pool at once | The cause of the smaller effect is unknown | Not planned: low value for its cost |

## Experiments

### 1. Second opinion on new questions (highest priority)
- **Question:** does one answer from another model detect errors better than one answer from the top passage, on questions never used?
- **Hypothesis:** other model − top passage is above zero for Qwen. No direction is assumed for flan-t5.
- **Design:** 600 or more new questions per dataset, SQuAD v2 from articles not used so far. Same prompts. Answers: six passages and top passage, both models.
- **Baselines:** single-depth scores, one random sample (same number of extra calls).
- **Analysis:** AUROC differences, cluster bootstrap, Holm; combined regressions fitted on the old questions only. Plan and code committed first.
- **Success:** the Holm-corrected interval excludes zero. **Failure:** the 90% interval lies inside ±.03 or the sign reverses.
- **Cost:** three short generations per question and model, about 1.5 to 2 hours of GPU time with retrieval and entailment scoring.
- **Check first:** whether enough unused SQuAD v2 articles exist in the training split, since the validation split has only 35.

### 2. A larger model
- **Question:** does the top-passage check still match three depths, and does a second opinion still help, on a 7-8B model?
- **Design:** the reduced prompt set of experiment 1 instead of the full v4d design, which mostly repeats known contrasts.
- **Cost:** does not fit in 6 GB without compression that changed answers in a pilot. Needs an outside GPU with 16 GB or more. In the v4d pilot, 4B models took 36 to 44
  seconds per question for 10 prompts and 10 samples on a T4; time must be measured again for the reduced set.
- **Stop rule:** do not run unless experiment 1 leaves a clear question for it.

### 3. Another domain
- **Question:** do the findings hold outside Wikipedia?
- **Design:** one dataset with a non-Wikipedia corpus and a usable licence, chosen before any answer is generated.
- **Cost:** similar to experiment 1.

### 4. Better error labels
- **Question:** do the main contrasts survive labels that are not based on token overlap?
- **Design:** a second, independent annotator judges the 170 sampled answers and a new sample of refusals; agreement is reported; contrasts are recomputed under a relaxed label.
- **Cost:** no GPU, a few hours of human time.

## Engineering

| Item | Reason | Status |
|---|---|---|
| Results tables generated from result files and checked in CI | Hand-copied numbers drift | Done |
| Checking scripts never overwrite published tables | `v4c_verify.py` did | Done |
| Cross-validation folds independent of the NumPy build | Fitted results moved by about .002 | Done: recorded for v4, stable rule from v4e on |
| Off-device copy of `results/` (about 115 MB) | Raw answers exist in one place and cannot be regenerated bit for bit | **Open** |
| Test the download step of `v4_setup.py` on a clean machine | Only the offline check has been run | Open |
| Shared module for loading and bootstrapping instead of `experiments/v4*_analyze.py` importing each other | Easier to extend; v4 and v4c files are hash-locked, so only new code can move | Open, with experiment 1 |

## Not planned
- **Full v4d run** (four 3-4B models, 30 to 35 GPU hours). Simulation suggests it would mostly repeat known results and probably leave the open questions open.
- New ways to combine signals. The present differences between combinations are smaller than their uncertainty.
