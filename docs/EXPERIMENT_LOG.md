# Experiment & Audit Log — Uncertainty-RAG / NCD-Gate

**Start time**: `2026-12-20T05:43:55+05:30`  
**Hard wall-clock deadline**: `2026-12-20T08:43:55+05:30` (3 hours; target wrap-up before `08:30`)  

**Base commit**: `0a4ef35` (with prior v0.2.0 refactor and `*_portion` runs preserved untouched)  
**Environment**: Windows, Python `3.10.10`, CPU-only inside sandbox (`CUDA` unavailable), `TRANSFORMERS_OFFLINE=1`, `HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`.

---

## Chronological Log

| Time (IST) | Phase / ID | Action / Command | Duration | Outcome & Key Notes |
| :--- | :--- | :--- | :--- | :--- |
| `05:45:41` | Audit-01 | Repository & core module read-only audit (`data_pipeline.py`, `policies.py`, `selectors.py`, `calibration.py`, `generator.py`, `nested.py`, `grounding.py`, `metrics.py`, `cache.py`, `run_nested_benchmark.py`, `config.py`, `retriever.py`, `reranker.py`, `token_util.py`, `score_minicheck_portion.py`) | ~2 min | Inspected all core modules and existing docs/metadata. |
| `05:46:26` | Audit-02 | Quantitative diagnostic script (HF cache, SQLite cache, cross-split negative leakage, split balance, input-token overflow, latency distortion, CRC marginal risk, policy reproducibility) | 89 s | **Found 6 critical issues**: (1) `squad_v2` `dev_sup in test_neg=1`, `boolq` `test_sup in cal_neg=1`, 20–23 shared distractors; (2) `hotpotqa_fullwiki` unbalanced `0/1/2` strata across splits (`test`: 7/5/3, `cal`: 1/2/3); (3) `UABA-Orig` capped at `cfg.max_budget=448` vs `TopK` `512`; (4) `flan_t5_portion` had `220` nested prompts `>512` input tokens (max `622`); (5) cached `nli_latency_ms` mean `0.308 ms` and `retrieval_latency_ms` mean `14.4 ms`; (6) `C=0.5` fixed across `29–39` features on small `n_dev`; plus `README.md` typo (`n=10` vs actual `n=6` in `run_meta_qwen15b_portion.json`). Policy re-run exact match: max `|F1 diff| = 0.0`. |
| `05:49:23` | Test-00 | Baseline `python -m pytest -v` | 129 s | `22 passed, 1 warning` (CUDA init warning inside sandbox). |
| `05:49:23` | Probe-SmolLM2-fp32 | `SLMGenerator("HuggingFaceTB/SmolLM2-1.7B-Instruct")` float32 CPU load probe | cancelled at 163 s | Local cache confirmed complete (`model.safetensors` 3.42 GB, Apache 2.0), but float32 CPU loading stalled >2.5 min (likely RAM thrashing / 6.85 GB FP32 allocation). Will test `bfloat16` in Step 3.3 time-boxed 60 s probe. |
| `05:54` | Fix-01 | Beginning Step 1 implementation of all critical integrity, fairness, latency, and CRC/calibration fixes. | — | All new pilot runs will be isolated under `results/pilot_v2/`, `analysis/pilot_v2/`, `plots/pilot_v2/`. Existing `*_portion` files will NOT be touched. |
| `06:00` | Fix-02 | Completed edits to `data_pipeline.py`, `selectors.py`, `grounding.py`, `reranker.py`, `retriever.py`, `calibration.py`, `policies.py`, `run_nested_benchmark.py`, `score_minicheck_portion.py`, `plotting.py`, and 5 new tests. | ~6 min | Added split-first isolated negative pools, `validate_zero_split_leakage`, stratified group splitting, `max_budget >= base_budget` fix, per-pair uncached latency caching, Cluster-CRC + audit table, dev-only GroupKFold Brier `C` selection, RQ2 Fisher + cluster-perm tests, and cost-frontier sweep. |
| `06:04:56` | Test-01 | `python -m pytest -v` (27 tests) | 222 s | **`27 passed, 1 warning`** (CUDA sandbox init warning only). |
| `06:05` | Pilot-A | Launched `flan_t5_pilot_v2` (`google/flan-t5-base`, `n_per_dataset=60`, `depths=[1,2,4,6]`, `max_ctx=384`, `--split-mode isolated`, `--output-dir results/pilot_v2 --analysis-dir analysis/pilot_v2`). | `4347.0 s` | Exit 0. Zero leakage across all 4 datasets & 3 split pairs. Zero nested/TopK prompts `>512` (max `498`). Uncached NLI `2504.7 ms`, rerank `2070.1 ms`, gen `3247.6 ms`. |
| `07:15` | Audit-03 | Live web verification of 2024–2026 references (`Adaptive-k`, `AB-RAG`, `Sufficient Context`, `Axiomatic RAG UQ`, `MiniCheck`, `CRC`, `SeaKR`, `DRAGIN`, `AdaCAD`) + ethical/contamination audit. | ~2 min | Flagged HotpotQA `train` pretraining risk, `hotpotqa_fullwiki` `0`-supporting label conflict, `hallucinated` blind spot, CRC `minicheck` refusal inflation, and `AB-RAG` supervised vs training-free mismatch. |
| `07:18` | Fix-03 | Added `AB-RAG-TF`, `AB-RAG (Learned)`, `Sufficient-Context-Gate`, `Axiomatic-UE Gate`, `minicheck_accepted_only`, `unsupported_answer`, `f1_context_faithful`, fast rank-based bootstrap, `--re-eval-only`, and 3 regression tests (`tests/test_policies_and_cost.py`). | ~2 min | `tests/test_policies_and_cost.py`: **`8 passed, 1 warning`** (`28.3 s`). |
| `07:20:44` | Pilot-A-ReEval | `run_nested_benchmark.py --tag flan_t5_pilot_v2 --re-eval-only` | `327.5 s` | Exit 0. `NCD-Gate` tied #1 F1 (`0.617`, `290.0` tok, `5.30s`), beat `AB-RAG-TF` & `Axiomatic-UE` AUROC (95% CI excludes 0), `NCD-Gate-3Action` activated. |
| `07:26` | Plot-A | `plotting.py --tag flan_t5_pilot_v2 --plots-dir plots/pilot_v2` | `37 s` | Exit 0. Saved `ncd_01`–`ncd_05` (`.png`/`.pdf`). |
| `07:26:40` | Pilot-B | Launched `qwen15b_pilot_v2` (`Qwen/Qwen2.5-1.5B-Instruct`, `n_per_dataset=12`, `depths=[1,2,4]`, `max_ctx=320`, `--split-mode isolated`). | `2424.5 s` | Exit 0. Zero leakage. `NCD-Gate` AUROC `0.8361` vs `Confidence-Only` `0.4732` (CI excludes 0), `NCD-NoGrounding` dropped `-0.1570` (CI excludes 0). Negative policy-F1 result: `Confidence-Only`/`AB-RAG-TF` scored `0.575` vs `NCD-Gate` `0.533` (`1` question diff on `n_test=24`). |
| `08:07` | Plot-B + XM | `plotting.py --tag qwen15b_pilot_v2` + built `analysis/pilot_v2/cross_model_pilot_v2_summary.csv`. | `~25 s` | Exit 0. Saved `ncd_01`–`ncd_05` (`.png`/`.pdf`) and cross-model summary. |
| `08:08` | Docs | Wrote `RESEARCH_AUDIT.md`, `FULL_SCALE_ROADMAP.md`, `REPRODUCIBILITY.md`, `PILOT_RESULTS.md`, updated `README.md`. | ~4 min | Deliberately skipped `MiniCheck` rerun on Pilot v2 & full `SmolLM2` run to preserve buffer before `08:30` for final 30-test verification & handover. |
| `08:16` | Ext-01 | Added 3 non-abstaining causal interaction features (`stab_x_entail`, `stab_x_ungrounded`, `flipped_x_ungrounded`), 5-state RQ2 (`"Abstained"` separate), `test_causal_stability_grounding_interactions_exclude_abstentions`, `run_corruption_pilot.py`, and `analyze_failures.py`. | ~3 min | Integrated cleanly. |
| `08:19` | Ext-02 | Re-eval Pilot A & B with interaction features (`run_nested_benchmark.py --re-eval-only`). | `17m 32s` | Flan-T5 `NCD-Gate` F1 `0.617 → 0.620` (`unsupported_answer 0.117 → 0.075`); caught **ablation leak**: `NCD-NoGrounding` indirectly saw NLI via `stab_x_*`/`stab_entail_delta` on Qwen (`0.679 → 0.835`). Fixed immediately in `policies.py` + regression test. |
| `08:37:26` | Ext-03 | Extracted structured failure cases (`analyze_failures.py:extract_failures`) into `analysis/pilot_v2/failure_cases_*.csv`. | `63 s` | Caught cross-model adversarial FP (`"Cobham-Edmonds"` fooled Flan-T5, Qwen, NLI `0.83–0.99`, AND CRC) and `13` uniq Q NLI false negatives (`"Griffon Bleu de Gascogne"`, `"Martin Lawrence"` at `f1=1.0`, `nli=0.01–0.13`). |
| `08:38` | Ext-04 | Wrote `FAILURE_ANALYSIS.md` with honest Go/No-Go verdict; skipped running `run_corruption_pilot.py` & MiniCheck cross-check due to `08:43:55` hard deadline (both scripts kept ready-to-run). | ~2 min | Final targeted regression tests verifying interaction terms & NLI-free `NCD-NoGrounding`. |

---

## v4 session, 2026-12-25 (GPU: RTX 3050 6 GB, torch 2.5.1+cu121)

| Time (IST) | ID | Action | Outcome |
| :--- | :--- | :--- | :--- |
| before 19:00 | V4-Audit | Code audit, recomputation of saved runs, literature check | `AUDIT_V4.md`, `analysis/v4/audit_saved_runs.csv`; prior code copied to `archive/v0.3.1_snapshot/` |
| 19:00-19:10 | V4-Fix | Raw-logit telemetry, all-passage NLI, SGR bound, boolean parsing, dtype/NaN guard, Windows test | Regression tests in `tests/test_v4_controls.py` |
| 19:07 | V4-Data | `python experiments/v4_run.py prepare` | 630 questions x 3 datasets, whole-corpus retrieval (8 min) |
| 19:17 | V4-Protocol | `experiments/V4_PROTOCOL.md` written and hashed (`results/v4/protocol.sha256`) before any main-split output | 27 flan and 12 qwen pilot questions had been generated |
| 19:17-19:23 | V4-Gen-1 | First background run, stopped by me during the pilot split | Long T5 batches spilled out of VRAM (0.1 to 6.3 s/item). Batches are now sized by prompt length. No main rows were written. Pilot rows from both batchings are mixed; pilot is never used in results |
| 19:24 | V4-Gen-2 | `bash experiments/v4_generate_all.sh` | Superseded by V4-Gen-3 |
| 19:29 | V4-Gen-3 | Stopped and restarted during the Qwen pilot (still no main rows) | Allocator fragmentation spilled Qwen batches; cached VRAM is now released between batches and the token cap is 5,000. Peak 4.4 GB. Expected about 2 h for 1,200 questions x 2 models |
| 20:10-20:15 | V4-Flan | flan-t5 main split: 1,200 rows + NLI | Complete |
| 21:53 | V4-Interrupt | Computer shut down (Windows event 1074) with 960/1,200 Qwen rows saved | Saved rows complete and unique. Log kept as `results/v4/generate_part1.log` |
| 22:51-23:09 | V4-Resume | Last 240 Qwen questions + NLI (`generate_part2.log`) | Same sampling seeds as an uninterrupted run |
| ~23:10 | V4-Result | `v4_analyze.py --split main --tags flan qwen` | 7 of 8 planned contrasts favour nested; H3 on flan inconclusive (+.015, p_holm .408). Full output: `analysis/v4/main_report.txt` |
| ~23:12 | V4-Verify | `v4_verify.py`: separate recomputation from raw rows | 8 signal AUROCs match, largest difference 2.2e-16 (the refusal rule is shared code) |
| ~23:12 | V4-Explore | `v4_explore.py` (post hoc, designed after seeing the results) | One top-1 comparison matches the full nested signal in the combined model (-.004, -.002) |
| 23:14 | V4B-Plan | `V4B_CONFIRM_PROTOCOL.md` hashed before generation. `v4_confirm.py` was finished and hashed after flan generation had begun writing rows, before any of them was read; its docstring ("before the confirmation data existed") is therefore slightly wrong and is kept so the hash still matches | Hashes in `results/v4/protocol.sha256` |
| 23:15-00:22 | V4B-Run | `v4_confirm.sh`: 600 unused questions x 2 models | Complete |
| 00:23 | V4B-Result | `v4_confirm.py` | C3 equivalence holds on both models. C1 holds on Qwen (+.097, p_holm .004), not flan (+.006, .857). C2 is not significant after correction (flan +.016, .302; Qwen +.038, .060) |
| 00:30 | V4-Paper | `paper/v4/main.tex` written; tables generated by `v4_tables.py` | `latexmk` hung and was stopped; built with `pdflatex` + `bibtex` |
| 00:25 | V4-Test | Full suite in three parallel CPU groups | 45 passed |

**Departures from `V4_PROTOCOL.md`:** none in data, signals or tests. The run was interrupted and resumed as above. The post hoc
checks and the confirmation study are additions, labelled as such in the paper.

## v4c session, 2026-12-26 (weaker retrieval, ten samples, audits)

| Time (IST) | ID | Action | Outcome |
| :--- | :--- | :--- | :--- |
| 07:20 | V4C-Recall | Gold recall of BM25 measured on two pool sizes, no answers generated | Larger pool chosen: recall@1 .670/.532/.712 against .880/.845/.785 |
| 07:26 | V4C-Plan | `V4C_PROTOCOL.md`, `v4c_run.py`, `v4c_analyze.py` and questions hashed before any v4c study answer | `results/v4c/protocol.sha256`. The new Qwen sampler had been tried on 24 pilot questions: greedy mode matched 23 of 24 saved answers |
| 07:27-10:16 | V4C-Run | `v4c_all.sh` | All answers complete. The computer restarted about 10:17 during the last NLI step, which was rerun from cache at about 10:20. Hashes still matched |
| 07:28 | V4-StatsAudit | `v4_stats_audit.py`: new bootstrap code and seed, statsmodels Holm, fold check, null simulation | All contrasts reproduce; false-positive rate .06 and .04 (300 runs each). C3 equivalence holds at .02, not at .015 |
| 07:30 | V4-Labels | AI judgement of 170 sampled answers, blind to signals (`v4_label_check.py`) | F1 errors judged right: 5/60 flan, 8/60 Qwen (plus 5 borderline each). H1-H4 conclusions unchanged with a relaxed label. No human has checked the labels |
| 10:25 | V4C-Weak | `v4c_analyze.py weak` | After Holm: flan only W1 (+.069); Qwen W1 (+.064), W4 (+.035), W5 (+.030). W6 equivalence holds on both |
| 10:25 | V4C-Samples | `v4c_analyze.py samples` | Ten samples beat nested on flan (-.046, p_holm .040), unresolved on Qwen. S3 significant on both (+.019, +.029) |
| 10:35 | V4C-Verify | `v4c_verify.py` | Separate recomputation matches, largest difference 2.2e-16 |
| 10:45 | V4C-Paper | Title no longer says "matched-budget"; references checked against arXiv, ACL Anthology, Crossref and JMLR; new sections added | 47 tests passed. Holm (1979) and the BM25 reference were confirmed by web search only |

**Departures from `V4C_PROTOCOL.md`:** none. The combined models with mean disagreement of ten samples are post hoc and labelled so.

## v4d session, 2026-12-26 (other model families) - in progress

| Time (IST) | ID | Action | Outcome |
| :--- | :--- | :--- | :--- |
| 10:30 | V4D-Audit | Hardware, access, licences, model-specific assumptions | 6 GB GPU: 3-4B models need quantization. New models need transformers >= 4.51, so they run in `ragenv/v4d` (4.57.1); v4's environment is unchanged and still does NLI. Llama and Gemma access granted to the author the same day |
| 10:36 | V4D-Check | `v4d_analyze.py` run on the original data | Reproduces the published v4 and v4c contrasts for both models |
| 10:40-11:15 | V4D-Precision | Pilot answers only | 4-bit rejected: it changed 8 of 30 Qwen3 answers and 16 of 45 Qwen2.5-1.5B answers. 8-bit (threshold 0, batch 2) changed 3 of 30. The adapter in half precision matches 43 of 45 saved v4 answers |
| 11:19 | V4D-Crash | Windows bugcheck 0x119 (graphics scheduler) under GPU load; the 10:17 restart was also unclean | No results lost. Added a VRAM cap (error instead of spilling) and pauses at 80 C |
| 11:30-12:00 | V4D-Memory | transformers 4.57 with torch 2.5 used quadratic-memory attention | Grouped-query SDPA switched off (same mathematics). Peak 5.27 GB at 2,233 tokens. The argmax sampler had matched greedy on 12 of 12 before this change |
| 12:00 | V4D-Kaggle | Generation moved to Kaggle T4 GPUs at the author's request | Models can run uncompressed (bf16), so the 8-bit plan was dropped before any `main` answer existed. Local analysis is unchanged. `v4d_kaggle.py` and `v4d_kaggle_job.py` rehearsed locally on 2 pilot questions with `qwen25new`; not yet run on Kaggle |
| 12:35 | V4D-Audit2 | Pre-Kaggle audit (`AUDIT_V4D_PREKAGGLE.md`) | 3 Critical, 7 High findings. 240 of 240 stored v4 answers reproduced with separate code; 1,890 labels match the source datasets |
| 12:52 | V4D-Fixes | All Critical and High items fixed; protocol amended before the lock | `generator.py` gained one extra output field (`raw_text`); v4 contrasts are unchanged. Paper: post hoc split by top passage, two limitations, one sentence in the conclusion. Local rehearsal with interruption and resume passed. Nothing uploaded |

No v4d answer to a `main` question exists yet, and the protocol is not yet hashed.

**Label adjudication sheet (2026-12-26).** `experiments/v4_label_adjudicate.py build` joined the 170 sampled items to the raw datasets and saved v4 outputs. The reviewer's workbook hides
model, F1 label and AI label. 18 HotpotQA items have an evidence page that is not in the local data. No human verdict exists yet. The reviewer sees evidence passages, which the AI labeller did not.

**First human verdicts (2026-12-26).** The author listed 64 of the 170 items as correct, in chat; these were entered as "Right" in the workbook. The other 106 stay blank until the author says what
they are. Nothing scored yet. Comparison with the AI labels was looked at once to test for a numbering slip (none) and was not shown to the author.

**Human label check scored (2026-12-26).** The author said the 106 unlisted items are all wrong; `v4_label_adjudicate.py score` wrote `analysis/v4/label_adjudicated.csv`. F1 errors judged right:
8/60 flan, 10/60 Qwen; F1 successes judged wrong: 2/25 each. Stratum-weighted F1 label accuracy .900 and .879. AI and author agree on 156 of 159 items the AI did not call borderline.
The verdicts are the first pass, before any disagreement was shown. Items 12 and 57 may be slips and were raised with the author; any later change must be recorded here. Paper label-section text updated.

**Two verdicts corrected (2026-12-26).** After seeing the disagreements with the AI, the author changed item 12 (Wrong to Right) and item 57 (Right to Wrong). Both are Qwen F1 errors, so every
count against F1 is unchanged; agreement with the AI goes from 156 to 158 of 159. These two are not blind. First pass kept in `analysis/v4/label_adjudicated_first_pass.csv`.

**First Kaggle test (2026-12-26).** Private dataset and notebook, 2 x T4, pilot questions only (12), Qwen3-4B and Phi-4-mini, bf16. Queued about 2 h 10 min, ran 14 min (0.23 GPU h), no failures.
24 rows valid and merged. Peak memory on the longest prompt 13.1 and 12.5 GB of 15.6. Generation took 44 (Qwen3) and 36 (Phi) s per question, so 1,200 questions would need about 14.7 and 12.0 h:
more than one 8.5 h session each. T4s have no native bf16, which may explain the speed; fp16 (v4's Qwen precision) has not been timed there. Qwen3 reached the token limit in 9.2% of greedy
outputs, once cutting off the answer itself. Protocol still unlocked; no main question answered.

## v4d statistics fixes, 2026-12-26 and 27 (branch `v4d-stats-fixes`)

| Date | ID | Action | Outcome |
| :--- | :--- | :--- | :--- |
| 26-27 Dec | V4D-Stats | Regressions refitted in every bootstrap draw; ±.03 near-zero rule; cut-off answers reported; protocol amended before the lock | 92 tests pass; 299 original files unchanged. Interrupted once when the app closed; finished parts kept |
| 27 Dec | V4D-Sim | 14 settings x 240 studies, 16-test families, near-zero rule, raw text to tables | H4 coverage 82.9-96.7% before, 94.2-100% now; 4.5% false findings per family; less power for small gains |
| 27 Dec | V4D-Recheck | v4's regression contrasts with refitted intervals (`v4d_recheck_v4.py`) | H1-H4 conclusions hold. W1, W4, W5 on Qwen, S1 on flan and S3 on both are no longer significant after Holm. H4 on flan is no longer inside ±.03. Paper not changed |

Family check enlarged from 120 and 60 to 400 and 200 families, before any family result was seen, once a faster exact bootstrap was available. Details: `STATS_VALIDATION_REPORT.md`.

**Paper updated (2026-12-27).** At the author's request, every regression contrast in `paper/v4` now uses refitted intervals (`v4_corrected.py`, `analysis/v4_corrected/`). Estimates are unchanged. The departure from the plans and
every changed conclusion are listed in the paper's Appendix B. The earlier paper is in `archive/paper_v4_before_corrected_intervals/`; `analysis/v4` is untouched.

**Project audit (2026-12-27).** `PROJECT_AUDIT.md`: finish the two-model paper, do not run v4d as planned. No decision by the author yet; the v4d protocol stays unlocked.

**Repository rebuilt for publication (2026-12-27).** Pilot code and results moved to `legacy/` and `uncertainty_rag/pilot/`; ten unused import wrappers removed (still in Git history). Added `uncertainty_rag/ask.py`,
`data/v4_scores.csv`, `reproduce_headline.py` (10 of 10 headline results match) and CI. `plots/v4/fig2_contrasts` still showed the old H4 intervals and was redrawn from `analysis/v4_corrected`; the paper does not use that figure.

**Folds depend on the NumPy build (2026-12-27).** CI on another machine gave slightly different regression results. `GroupKFold` orders equal-sized clusters with an unstable sort, so the same seed gives other folds with
NumPy 2.2.6 than with the study's 1.26.4. With those folds, H4 is .0180 instead of .0199 (flan) and .0390 instead of .0395 (Qwen); C3 is .0054 instead of .0076 and .0013 instead of .0035. H1 to H3 fit nothing and are
identical. No published number was changed. The study's folds are now recorded in `data/v4_scores.csv` and `reproduce_headline.py` uses them; its tolerance for fitted results went from .002 to .0001.

**Pilot outputs removed from the repository (2026-12-27).** At the author's request, the 118 tables and plots in `legacy/pilot/analysis` and `legacy/pilot/plots` are no longer tracked. They remain in Git history (`4b5c08e`) and on the author's computer.

**Exploratory robustness checks (2026-12-27).** `robustness.py` uses the other model's six-passage answer as the comparison, and adds results per dataset, calibration and error at 50% coverage. Designed after all v4 results
were seen, on both splits, so it is not confirmatory. `data/v4_scores.csv` gained the column `dis_other`; all other columns are identical. `v4c_verify.py` used to overwrite `analysis/v4/samples10_posthoc.csv` when run; it now
writes only with `--write`. The published table was not changed.

**v4e started (2026-12-27).** Plan and code were committed (`91f11dc`) and pushed before any answer was generated. Environment check on the pilot questions: flan-t5 reproduced 180 of 180 stored answers, Qwen 179 of 180.
The plan set no pass mark; the one different answer is reported here, and its cause was not established. Generation was stopped after 300 flan-t5 questions because another program needed the GPU, and resumes from the saved rows.
