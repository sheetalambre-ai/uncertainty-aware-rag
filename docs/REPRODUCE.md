# Reproducing the study

Covers v4 (main), v4b (confirmation), v4c (weaker retrieval, ten samples) and v4e (anchored control).
The older [REPRODUCIBILITY.md](history/REPRODUCIBILITY.md) describes the superseded pilot. To check the headline results without a GPU, run
`python experiments/reproduce_headline.py`. The paper is an unpublished draft and is not in this repository, so the last table step works only where `paper/v4` exists.

## 1. Environment
Python 3.10, an NVIDIA GPU with at least 6 GB, about 16 GB RAM and 10 GB disk. Commands use a bash shell (Git Bash on Windows).
```
python -m venv venv && source venv/Scripts/activate      # Linux: venv/bin/activate
pip install -r requirements-v4.txt
python experiments/v4_setup.py                           # downloads pinned models and datasets (about 5 GB)
python experiments/v4_setup.py --check                   # offline check of every revision
```
Model and dataset commit hashes are in `experiments/v4_setup.py`. All later steps run offline.
The download mode has not been tested on a clean machine; `--check` has been run on the study machine.

## 2. Generate
| Step | Command | Time on RTX 3050 6 GB |
|---|---|---|
| Questions, retrieval, reranking | `python experiments/v4_run.py prepare` | 8 min |
| v4 answers and NLI | `bash experiments/v4_generate_all.sh` | 2.5-3 h |
| v4b answers and NLI | `bash experiments/v4_confirm.sh` | 1 h |
| v4c BM25 retrieval | `python experiments/v4c_run.py prepare` | 1 min |
| v4c answers, samples, NLI | `bash experiments/v4c_all.sh` | 2 h 45 min |
| v4e answers | `python experiments/v4e_run.py check flan`, then `generate flan` (then `qwen`) | about 40 min (planned) |

There is no saved index: `prepare` rebuilds embeddings and BM25 from the datasets, and stores the retrieved passages in
`questions.jsonl`. `v4_setup.py --check` compares those files with the recorded hashes. Every step resumes after an interruption.
Seeds: 20261225 for question choice, subsets and orders; per-batch or per-question seeds derived from it for sampling.
Half-precision GPU results can differ in rare ties on other hardware or batch sizes, so expect close, not identical, answers.

## 3. Analyse (CPU, a few minutes)
| Output | Command | Used in |
|---|---|---|
| `analysis/v4/main_*.csv` | `python experiments/v4_analyze.py --split main --tags flan qwen` | Table 1, dataset and policy tables, Figs 1-2 |
| `explore_*.csv` | `python experiments/v4_explore.py flan` (then `qwen`) | single-comparison and exploratory tables |
| `confirm_*.csv` | `python experiments/v4_confirm.py` | confirmation table |
| `weak_*.csv` | `python experiments/v4c_analyze.py weak` | weaker-retrieval table |
| `samples10_*.csv` | `python experiments/v4c_analyze.py samples` | ten-sample table |
| `stats_audit_*.csv` | `python experiments/v4_stats_audit.py recompute` (then `coverage`) | margin sensitivity, false-positive check |
| `label_check*.csv` | `python experiments/v4_label_sample.py results/v4c/label_sample.csv`, then `python experiments/v4_label_check.py results/v4c/label_sample.csv` | label check |
| pass/fail | `PYTHONPATH=. python experiments/v4_verify.py` and `python experiments/v4c_verify.py` | separate recomputation of the signals; the second also writes `samples10_posthoc.csv` |
| `analysis/v4d_checked/original/*` | `python experiments/v4d_analyze.py model flan --original --out analysis/v4d_checked/original` (then `qwen`); `python experiments/v4d_recheck_v4.py confirm flan` (also `weak`, and `qwen`) | refitted intervals, first part |
| `analysis/v4_corrected/*` | `python experiments/v4_corrected.py part change flan` (also `explore`, `posthoc`, `relaxed`, and `qwen`), then `merge` | corrected intervals for every regression contrast in the paper |
| `analysis/v4e/*` | `python experiments/v4e_analyze.py selftest`, `part flan`, `part qwen`, then `merge`; check with `v4e_verify.py` | anchored control |
| `analysis/robustness/*` | `python experiments/robustness.py flan` (then `qwen`); needs only `data/v4_scores.csv` | exploratory checks |
| tables in `docs/RESULTS.md` | `python experiments/make_results.py` (`--check` in CI) | results page |
| `paper/v4/tables/*.tex` | `python experiments/v4_tables.py` | all tables (needs `analysis/v4_corrected`) |
| `plots/v4/*` | `python experiments/v4_figures.py main` | figures |

Paper: in `paper/v4`, run `pdflatex main`, `bibtex main`, then `pdflatex main` twice. Tests: `python -m pytest -q`.

## 4. What was held out
- v4: plan hashed before any main answer. Combined models are cross-fitted with whole clusters held out; no threshold is tuned.
  Regularisation is fixed at C = 1. The stopping gate's thresholds are reported as a sweep, not selected.
- v4b: 600 questions never used in v4. Combined models are fitted on v4 rows only, minus any row that shares an article or
  passage with the question scored. The idea tested (one top-1 call) came from v4, so only v4b tests it fairly.
- v4c: plan **and** code hashed before generation (`results/v4c/protocol.sha256`), but on the v4 questions, so it varies the
  setup and is not a fresh-question replication.
- v4e: plan and code committed to Git before generation (`91f11dc`), on the v4 and v4b questions. It tests a new control, not new questions.

## 5. Not included
`results/` is git-ignored. It contains dataset text (SQuAD, BoolQ and HotpotQA are CC BY-SA), so check
[DATA_AND_MODELS.md](DATA_AND_MODELS.md) before publishing it. Without it, section 2 must be rerun.
