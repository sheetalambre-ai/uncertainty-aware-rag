# Roadmap to an arXiv paper (after v4)

Supersedes `FULL_SCALE_ROADMAP.md` for the paper in `paper/v4/`.

## What the evidence supports (updated 2026-12-26 after v4c)
| Claim | Status |
|---|---|
| Nested agreement beats random subsets at equal generation count | Supported on both models, also with weaker retrieval (about half the size) |
| It beats reordering | Supported with the original retrieval; not significant with weaker retrieval |
| It beats sampling | Three samples: Qwen only. Ten samples: no (worse on flan-t5, unresolved on Qwen) |
| It adds information beyond ten-sample semantic entropy | Supported on both models (+.019, +.029) |
| It adds to single-depth features | Original retrieval: both, small. Weaker retrieval: Qwen only |
| One top-1 call is equivalent to three depths (within .03) | Holds on unused questions and with weaker retrieval; smallest margin about .02 |
| One top-1 call improves on single-depth features | Not confirmed on unused questions; Qwen only with weaker retrieval |
| The trajectory improves stopping | Not supported |

## Done from the review
Title, statistics audit, margin sensitivity, reference check, pinned environment, weaker retrieval, ten samples, AI label check.

## Before submission
1. **Needs you:** check the 170 labels (`results/v4c/label_sample.csv` has the text; fill `human_label` in `analysis/v4/label_check_items.csv`).
2. **Needs outside compute:** a 7-8B model. Main remaining weakness.
3. Optional: a larger confirmation of C2 on questions never drawn (about 650 answered for Qwen, 2,000 for flan-t5, more with Holm).
4. Read cited papers in full, particularly the second half of Julka and the appendices of Perez-Beltrachini and Lapata.
5. Decide whether to release `results/` (contains CC BY-SA dataset text; see `DATA_AND_MODEL_LICENSES.md`). It exists only on this computer.
6. Check whether your arXiv account needs an endorsement for cs.CL.

## Reproduce
See `REPRODUCE_V4.md`.
