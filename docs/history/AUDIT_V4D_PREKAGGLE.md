# Pre-Kaggle audit of the v4d pipeline

Date: 2026-12-26. Nothing was uploaded, no `main` question was answered by a new model, and no existing file was changed: SHA-256 of 391 files (code, results,
analysis, paper) matched before and after. This audit was done by the same assistant that wrote the pipeline. Separate code was used where stated, but it is not a third-party review.

Labels: **BUG** = demonstrated by a test. **RISK** = plausible, not demonstrated. **LIMIT** = a limit of the design, not an error.

## 1. Executive verdict: SAFE AFTER FIXES. Do not run it as it stands.

- **The Kaggle job cannot currently work.** Every model download would crash (C1), and Qwen3 and Phi would probably run out of GPU memory (C2).
- **If only those were fixed, results could still be misleading.** Formatted answers such as `**Yes**` become refusals, and the raw text that would reveal it is not saved (C3).
- **The stored v4 results held up.** 240 of 240 answers were reproduced with separate code, all 1,890 questions and labels match the public datasets, and no fabricated,
  fallback or copied answers were found.
- **The headline comparison is weaker than the paper's framing (H1).** Nested agreement's advantage over random subsets shrinks to +.035 (flan) and .000 (Qwen) when the random
  subsets also contain the top passage. That bears directly on the question v4d is meant to answer.

The earlier 42-second rehearsal missed C1 because the job skips the download in local mode, and C2 because the laptop GPU supports a kernel that Kaggle's T4 does not.

## 2. Execution graph

| Stage | Code | Input -> output |
|---|---|---|
| Raw data | `v4_run.py:41 load_corpora` | SQuAD v2, BoolQ, HotpotQA validation -> passages, questions |
| Preprocessing | `v4_run.py:37 cap` (220 words); filters at 82-87 | drops HotpotQA yes/no items and refusal-like gold answers |
| Selection | `v4_run.py:90 choose` | seeded draw: 30 pilot + 600 main per dataset |
| Retrieval | `v4_run.py:102 prepare` | bge-small top 50 -> MiniLM reranker top 6 -> `questions.jsonl` |
| Perturbations | `controls.py:46 control_orders` | random nested subsets, 3 reorderings |
| Prompt | `generator.py:76 build_prompt`, `v4d_models.py:136` | question, passages, question type -> chat text |
| Model loading | `v4d_run.py:23 fetch`, `v4d_models.py:100 load` | pinned revision, bf16 |
| Greedy answers | `v4_run.py:151 generate` -> `generator.py:342 generate_batch` | 10 prompts per question |
| Samples | `v4d_models.py:157 sample_batch` -> `v4c_run.py:77 causal_samples` | 10 samples per question |
| Parsing | `generator.py:34 clean_generation`, `:66 finalize_prediction` | decoded text -> answer, or `unknown` |
| Storage | `v4_run.py:172-191` | `gen_<tag>_raw_<split>.jsonl`, appended every 12 questions |
| Kaggle | `v4d_kaggle.py` (bundle, push, start, pull), `v4d_kaggle_job.py` | one process per GPU |
| Scoring | `v4d_run.py:80 score` -> `v4_run.py:197 nli`, `v4c_run.py:155 semantic` | entailment, semantic entropy |
| Error label | `controls.py:32 qa_f1`; `v4_analyze.py:74` | error = token F1 < .5 |
| Analysis | `v4d_analyze.py:45 one`, `:73 combine`; `controls.py:81`; `v4_analyze.py:90, 103` | AUROC, cluster bootstrap, cross-fitted regression, Holm |

## 3. Data leakage

**No leakage of answers or labels into prompts was found.**

| Check | Result | Script |
|---|---|---|
| Duplicate ids / identical questions | 0 / 0 of 1,890 | `leak.py` |
| Question id or metadata in any prompt | 0 of 18,900 prompts | `leak.py` |
| Clusters shared by train and test folds | 0 | `adv.py` |
| Shuffled labels | AUROC .477 (LR+nested), .500 (nested); no hidden signal. The .477 is a small downward bias of pooled cross-fitting, so it is conservative | `adv.py` |
| Cached answers reused | Generation runs with `cache=None` (`v4_run.py:156`). Only entailment scores are cached, keyed by model and full text | read |
| Copied results between models or conditions | None: flan and Qwen agree on 41% of answers and share no identical NLL | `integrity.py` |

**Contamination that does exist**
- **L1, LIMIT. The 600 "unused" confirmation questions are not independent.** All SQuAD confirmation questions come from articles in the main study, and 100% (SQuAD), 98.5% (BoolQ) and 18%
  (HotpotQA) share at least one retrieved passage with it. They are new questions on largely the same material.
- **L2, LIMIT. Pilot and main overlap in passages.** 57% of SQuAD and 34% of BoolQ main questions share a passage with a pilot question. Precision was chosen on pilot answers. The effect is
  probably small, because no threshold was tuned there.
- **L3, LIMIT. Near-duplicates.** 17 pairs with embedding similarity above .9, 8 of them across splits. Too few to matter.
- **L4, LIMIT. Memorised benchmarks.** Without any passages, Qwen2.5-1.5B gets 13% (SQuAD), 20% (HotpotQA) and 55% (BoolQ) right on 120 questions each. Newer, larger models may know more.
- **L5, LIMIT. v4d reuses questions already analysed.** The hypotheses came from these 1,200 questions, so new models test transfer across models, not across questions.
- **L6. Label visible in file order (harmless).** Answerable and unanswerable SQuAD items alternate exactly. Order never enters a prompt or feature, and shuffling rows changed nothing.

## 4. Result integrity

**Clean:** no mock, hard-coded or simulated answers in the v4 to v4d path; no row with the fallback signature (0 input tokens); no empty generations in any stored file; 0 duplicate ids; protocol hashes intact.
The abstention fallback at `generator.py:484` is therefore unused, but it would be silent if reached.

**Confirmed defects**
- **C3, BUG. Formatting becomes refusal, and the evidence is lost.** `finalize_prediction("**Yes**", "boolean")` returns `unknown`. So do `*No*`, `1. yes` and `The answer is: yes`. Refusals leave the primary
  population, so this would change results. Only the parsed answer is stored (`v4_run.py:172`), so it could not be detected or repaired later. Qwen3 used no bold text in 30 pilot answers. Gemma, Llama and Phi are untested.
- **H2, BUG. An out-of-memory kill is reported as success.** `v4d_kaggle_job.py:61` tests `p.wait() > 0`, but a killed process returns -9. The job would print `failed: none`.
- **H3, BUG. A damaged last line blocks resuming.** If a process is stopped mid-write, the next run ends with `JSONDecodeError` (`v4_run.py:136`). The job itself stops processes this way at its time limit (line 56).
- **H4, BUG. Rows from the wrong model are accepted.** Qwen2.5 rows filed as `gemma3` passed `score()`. Rows hold a model name, but no revision, precision or GPU, and the name is never checked.
- **H5, BUG. The lock on main questions can be bypassed.** `v4d_kaggle.py job --split main` followed by `start` never calls `check_lock`. Neither does `v4d_run.py generate --split main`.
- **M1, BUG. The older loader accepts missing rows.** `v4_analyze.load` took 900 of 1,200 rows silently. v4d analysis is protected by an assertion (`v4d_analyze.py:34`), and all published files are complete.
- **M2, BUG. Stale metadata.** `results/v4d/meta_qwen3.json` describes an abandoned 8-bit laptop trial, and `metadata()` overwrites its file on every resume.
- **L7, BUG. "Unknown Pleasures" counts as a refusal** because any answer starting with "unknown" does (`metrics.py:52`). In the other direction, one stored Qwen answer in the weak-retrieval run is a refusal
  sentence scored as an answer. `Not provided in the context` would be scored as an answer too.

## 5. Statistics and methodology

- **H1, LIMIT, most important. The random-subset control mostly tests whether the top passage was included.**

  | Random subsets contain the top passage | flan gap (95% CI) | Qwen gap (95% CI) |
  |---|---|---|
  | never | +.120 (.028, .211) | +.171 (.087, .252) |
  | at size 4 only | +.128 (.061, .199) | +.068 (.003, .133) |
  | at sizes 2 and 4 | +.091 (.012, .165) | +.056 (-.024, .152) |
  | always | +.035 (.005, .073) | -.000 (-.037, .038) |

  Whether the top passage is included was random, so this is informative. But it was not planned, the last row has only 172 and 138 questions, and there the one-passage prompts are identical, which shrinks the gap by
  construction. On flan the first-to-last difference is itself unresolved (-.019, .180). It supports "agreement checks the answer against the top passage" more than "stability across depth matters".
- **H6, LIMIT. BoolQ says little for Qwen.** It answers "yes" to 266 of the 276 questions it does not refuse, so detecting errors is close to guessing which gold answers are "no". With six passages it scores .52 on
  120 questions, against .62 for always saying "yes". Conclusions about nested versus subsets and reordering survive without BoolQ; nested versus samples on flan changes sign (+.015 to -.006).
- **M3, LIMIT. SQuAD mostly measures answerability.** 81% (flan) and 71% (Qwen) of its errors are answers to unanswerable questions.
- **M4, BUG in degree. Intervals for regression gains are too narrow.** They hold the fitted model fixed. Refitting in each draw (120 draws) raises the standard error by 31% (flan) and 26% (Qwen). The v4 gains stay
  about 2.6 and 2.8 standard errors from zero, but borderline v4d results could flip.
- **M5, LIMIT. Limited power.** The smallest effect detectable with 80% power at the strictest Holm step is about .08 (H1), .06-.08 (H2), .07-.08 (H3) and .02-.04 (H4). Observed H3 and H4 effects sit at or below that,
  so "significant in three of four models" may fail even if the effects are real. No sample-size justification was written beforehand.
- **M6, LIMIT. Models share questions.** The same contrast correlates .04 to .24 between flan and Qwen across resamples. That is modest, but four models are not four fully independent replications.
- **Unequal budgets, disclosed.** Signals are matched on extra generations, not tokens.
- **Fair or correct:** Holm over a fixed family of 16; paired cluster bootstrap; AUROC agrees with scikit-learn; error labels agree with separate code; row order has no effect.

**Are the paper's conclusions too strong?** Its abstract already calls the signal modest and says most value comes from the top-passage comparison. But the conclusion answers "more than a perturbation check?" with "yes, but
modestly and conditionally". The table above should be reported next to that sentence.

## 6. Kaggle and reproducibility

- **C1, BUG. Every download crashes.** `v4d_run.py:30` measures free space in the Hugging Face cache folder, which does not exist on a fresh machine: `FileNotFoundError`. Demonstrated with an empty cache path.
- **C2, RISK, strong evidence. Memory is not safe at the chosen precision.** PyTorch's memory-efficient attention does not support bf16 on GPUs older than Ampere
  ([source](https://github.com/pytorch/pytorch/blob/v2.5.1/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp); the same rule is in 2.8, 2.9 and main). The T4 is older, so it falls back to a kernel whose
  memory grows with prompt length squared. Estimated from the real batches (longest prompt 1,751 tokens): the worst batch needs 7.1 GiB, with about 5.4 (Qwen3) and 5.8 (Phi) free. **89 and 48 of 1,588 batches do not fit,
  the first being the 15th.** Llama and Gemma fit. Not tested on a T4. bf16 is also emulated there, so speed is unknown.
- **H7, BUG. Resuming across sessions is not connected.** `pull` saves to `results/v4d_kaggle/output`, but `bundle()` looks for earlier rows in `results/v4d`. Without a manual copy, the next run starts from zero.
- **M7, RISK. Library conflict.** Kaggle's image asks for `transformers>=5.0.0`; the job installs 4.57.1, which needs `huggingface-hub<1.0`. pip should downgrade it, but this is untested, and torch is not pinned.
- **M8, RISK. Token for Gemma and Llama.** Kaggle's docs say secrets are added in the web editor and have no command-line support. Whether one stays attached to a script pushed from here is unverified.
- **M9, RISK. New adapters are untested with real weights.** Tiny random models of all four architectures gave identical greedy, uncached and shared-prefill answers, also beyond Gemma's 1,024-token window. But Gemma, Llama
  and Phi have never answered a real question here, and Qwen3 has never completed a smoke test.
- **L8, RISK. Bundle discovery** assumes Kaggle unpacks the uploaded zip (`v4d_kaggle_job.py:19`).
- **L9, BUG, small.** Two HotpotQA gold flags are missed when a page title appears with two texts (`v4_run.py:75`). This affects gold-at-rank analyses only.
- **Works:** resuming after 17 of 48 questions gave the same rows and seeds as an uninterrupted run, with no duplicates; a repeated run made 0 extra model calls; the Kaggle sign-in is readable by our script.

## 7. Independent reproduction

| Compared | Result |
|---|---|
| Fresh answers for 12 main questions x 10 prompts, own prompt and decoding code, no project imports | Qwen 120/120, flan 120/120 |
| Token confidence (NLL) | flan identical to 4 decimals; Qwen median shift .0018, maximum .0151, consistent with padding and batching in fp16 |
| 1,890 stored questions, gold answers and answerable flags against the raw datasets | 0 mismatches |
| Gold-passage flags | 2 differ (L9) |
| SQuAD answers lost to the 220-word limit | 0 of 315 |

Not reproduced: retrieval from scratch, entailment scores, and sampled answers. Answers came from stored passages.

## 8. Fixes, by priority

| Priority | Fix |
|---|---|
| **Critical** | C1: check free space on an existing parent folder, and rehearse the download with an empty cache |
| | C2: limit batches by prompt length squared, then test the longest prompt on a T4 |
| | C3: save the raw decoded text. Set formatting rules on pilot answers before the lock, apply them to all new models, and report results under the original parser too |
| **High** | H1: add the "top passage included" split to the v4d plan before the lock, and report it in the paper |
| | H2: treat any non-zero exit as failure, except our own time-limit stop |
| | H3: ignore and log an incomplete last line on resume |
| | H4: store and check tag, revision, precision and GPU in every row |
| | H5: check the lock inside `generate` and `start` |
| | H6: add results without BoolQ to the plan |
| | H7: add a merge step that validates pulled rows before reuse |
| **Medium** | M4: refit inside the bootstrap for regression contrasts; M5: state power; M2, M7, M8, M9: archive stale metadata, pin versions, test the token, smoke-test each model; M1, M3, M6: row-count check, and report as limits |
| **Low** | L1-L9: disclose the overlaps and closed-book rates; handle "Unknown ..." names; handle both upload layouts |

H1, H6 and M4 change the analysis plan. They must be written as dated amendments before any `main` answer exists.

## 9. Checklist before Kaggle

- [ ] C1-C3 and H2-H5, H7 fixed, each with a test that fails on the old code
- [ ] H1, H6, M4 decided and added to `V4D_PROTOCOL.md`
- [ ] Download rehearsed with an empty cache
- [ ] Bundle listed and searched for personal data again
- [ ] Smoke test on Kaggle, 12 pilot questions per model: raw text read by eye, refusal rate and token-limit hits checked
- [ ] Longest-prompt memory and seconds per question measured on the T4
- [ ] One forced interruption and resume on Kaggle
- [ ] Protocol and all run files hashed, including `v4d_kaggle_job.py`
- [ ] Your approval

## 10. Rerun the evidence

Scripts are in `experiments/audit_v4d/`; run them from the project root. They only read project files, but `adv.py` writes, so give it a copy.

    python experiments/audit_v4d/leak.py         # section 3
    python experiments/audit_v4d/integrity.py    # section 4
    python experiments/audit_v4d/gold.py         # labels against raw datasets
    python experiments/audit_v4d/stats.py        # section 5
    python experiments/audit_v4d/top.py          # H1 table
    python experiments/audit_v4d/sem.py          # near-duplicates, closed-book (GPU)
    python experiments/audit_v4d/repro.py        # section 7 (GPU)
    python experiments/audit_v4d/killjob.py      # H2
    ragenv/v4d/Scripts/python experiments/audit_v4d/tiny.py    # M9 (GPU)
    ragenv/v4d/Scripts/python experiments/audit_v4d/mem.py     # C2 (GPU)
    python experiments/audit_v4d/adv.py <folder> # needs <folder>/sb holding copies of experiments, uncertainty_rag, and in results/v4 and results/v4d the files it opens

C1: set `HF_HOME` to a folder that does not exist and call `v4d_run.fetch("qwen3")` with the download stubbed. C3: call `finalize_prediction("**Yes**", "boolean", 8)`.
H5: in a copy, run `v4d_kaggle.py job --tags qwen3 --split main` with no `protocol.sha256` present.

## Addendum, 2026-12-26: fixes made after your review

The sections above describe the pipeline as audited and are unchanged. All Critical and High items now have a fix, and each code fix has a test in `tests/test_v4d.py`.

| Item | Fix | Status |
|---|---|---|
| C1 | `v4d_run.py free_gb` looks at the nearest existing folder | Passes on an empty cache. The full model download is untested on Kaggle |
| C2 | Batches limited by tokens squared (`v4d_models.py`); `v4d_memory.py` tests the longest prompt before any pilot answer | Worst batch now needs under 3 GiB by estimate. **Not yet measured on a T4** |
| C3 | Raw text saved for every answer and sample; formatting removed when scoring; results also given under v4's parser | Changes 4 of 46,800 stored v4 answers. Unseen on Gemma, Llama and Phi |
| H1 | Split by top passage added to plan, analysis and paper | Done |
| H2 | Any non-zero exit is a failure, unless the job stopped the process; runs end themselves at the time limit | Done |
| H3 | An incomplete last line is dropped, kept in a side file, and regenerated | Rehearsed with a real model: same answers and samples |
| H4 | Every row stores model, revision, precision, GPU and library versions; mixed or wrong rows are refused | Done |
| H5 | One lock check in `v4d_lock.py`, called by `generate`, `job`, `push` and `start`, and again on Kaggle | Done. The protocol is **not** locked yet |
| H6 | Results without BoolQ added to plan and analysis; limitation added to the paper | Done |
| H7 | `v4d_run.py merge` validates pulled rows; `push` refuses while pulled rows are unmerged | Done |

**Correction to H1.** Section 1 calls the comparison weaker than the paper's framing. That was too harsh: the paper already attributed H1 mainly to the ranking and claimed no separate effect of rank. The new split supports that reading.

**Still open:** all Medium and Low items not listed here. M4 (refit the regression inside the bootstrap) changes the analysis plan, so it must be decided before the lock.
