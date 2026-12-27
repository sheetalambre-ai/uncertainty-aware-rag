# Uncertainty-aware RAG: detecting wrong answers by varying retrieval depth

[![CI](https://github.com/sheetalambre-ai/uncertainty-aware-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/sheetalambre-ai/uncertainty-aware-rag/actions/workflows/ci.yml)

Retrieval-augmented generation (RAG) systems give wrong answers as fluently as right ones. This project measures whether a wrong answer can be spotted by
asking again with fewer retrieved passages and checking whether the answer changes. It contains the RAG pipeline, a controlled evaluation on 1,800
questions with two small language models, and a command that applies the check to local documents.

## Why it matters

A system that can flag its doubtful answers can send them for review or decline to answer. Stability across retrieval depths looks like a natural signal for this,
but an answer can change for reasons unrelated to depth: any change to the input, or random sampling, can alter it. Without controls for those effects, a stability score
can look useful when simple repetition would do as well. The evaluation here compares it with such controls at the same number of extra generations.

## Key results

- **The signal is real.** Agreement across depths detects wrong answers better than random passage subsets or reordered passages, on both models.
- **Most of it comes from one cheap check:** does the answer match the one from the top passage alone? On 600 unused questions, this check and the full set of
  depths were equivalent within ±.03 AUROC, once combined with the model's other confidence scores.
- **It is a warning, not a guarantee.** About 1 in 3 answers is wrong when the two match, and about 2 in 3 when they differ.
- **It depends on retrieval quality.** With weaker retrieval, the advantage over random subsets roughly halves and stays significant for one of the two models.

> **Correction.** The first version of this repository (June 2026) reported a "statistically significant 15.55% F1 improvement" for a method called UABA.
> That claim is withdrawn because of data leakage and evaluation faults ([audit](docs/history/RESEARCH_AUDIT.md)). A second pilot was
> set aside because its main test was confounded ([reasons](docs/AUDIT_V4.md)). The earlier code is in [`legacy/`](legacy/README.md).

## Try it

Python 3.10 to 3.12. A GPU is optional. The first run downloads about 1.3 GB of models.

```bash
git clone https://github.com/sheetalambre-ai/uncertainty-aware-rag
cd uncertainty-aware-rag
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
python -m uncertainty_rag.ask --docs examples/docs "How wide is the mirror of the main telescope?"
```

```text
Answer:             2.4 metres
Top passage alone:  2.4 metres
Agreement:          1.00
Check:              same answer from the top passage
In the study:       33% of answers in this group were wrong (benchmark questions, not your documents)
Passages, best first: observatory.md, weather.md, staff.txt, staff.txt, observatory.md, weather.md
```

`--docs` takes any folder of `.txt` and `.md` files. Other options: `--model`, `--yes-no`, `--json`, `--offline`.

The check is imperfect in both directions, and the example documents show it:

| Question | Answer | Top passage alone | Check says | Truth |
|---|---|---|---|---|
| When could the public first visit the site run by Ines Okafor? | 1981 | unknown | answers differ | **1981 is right**: the question needs two passages |
| Did the spectrograph come into use before 2006? (`--yes-no`) | yes | yes | same answer | **Wrong**: it was first used in 2011 |

## Architecture

```mermaid
flowchart LR
    D[.txt and .md files] --> C[Split into passages] --> R[Hybrid retrieval<br/>BM25 + bge-small] --> X[Rerank, keep 6<br/>MiniLM cross-encoder]
    X --> F[Answer from<br/>all 6 passages]
    X --> T[Answer from the<br/>top passage alone]
    F --> K{Same answer?}
    T --> K
    K -- yes --> L[Lower risk]
    K -- no --> H[Higher risk]
```

The command costs one extra short generation per question. The evaluation shares its generation and agreement code and its
reranking model, but retrieves with bge-small alone, from passages of the benchmark datasets.

### Engineering decisions

| Decision | Reason |
|---|---|
| Every signal gets exactly three extra generations | No signal can win by querying the model more often |
| Batch size shrinks as prompts get longer | On Windows, a batch too large for a 6 GB GPU spills into system memory and slows down sharply instead of failing |
| Model and dataset revisions are pinned by commit | The answers can be regenerated from the same inputs |
| Bootstrap resamples articles or passages, not questions | Questions about the same text are not independent |
| Regressions are refitted in every bootstrap draw | Resampling finished predictions gave intervals that were too narrow |
| Cross-validation folds are stored with the scores | `GroupKFold` breaks ties differently between NumPy builds, which moved fitted results by about .002 |
| Numeric scores are published without question or answer text | Results can be checked without a GPU or redistributing dataset text |

## Evaluation method

```mermaid
flowchart LR
    Q[Question] --> R[Retrieve 50 passages<br/>bge-small] --> X[Rerank, keep 6<br/>MiniLM cross-encoder]
    X --> M[Main answer<br/>all 6 passages]
    X --> N[Nested<br/>top 1, 2, 4]
    X --> S[Random subsets<br/>1, 2, 4 passages]
    X --> P[Reordered<br/>6 passages, 3 times]
    X --> T[Sampled answers<br/>temperature 1, 3 times]
    M --> A{Agreement with<br/>the main answer}
    N --> A
    S --> A
    P --> A
    T --> A
    A --> E[How well does low agreement<br/>predict a wrong answer? AUROC]
```

Every signal gets exactly three extra generations, so none wins by asking the model more often. Token costs do differ: reordering and sampling read all six passages each time.

- **Data:** 400 questions each from SQuAD v2, BoolQ and HotpotQA, plus 600 unused ones for confirmation.
- **Models:** flan-t5-base and Qwen2.5-1.5B-Instruct.
- **Error:** token F1 below 0.5 against the reference answers. Refusals are left out of the main analysis.
- **Statistics:** AUROC averaged within dataset, 2,000 bootstrap draws over articles or passages, Holm correction over all eight tests.
- **Plans:** each was written and hashed before the answers it covers were generated: [main study](experiments/V4_PROTOCOL.md), [confirmation](experiments/V4B_CONFIRM_PROTOCOL.md)
  and [weaker retrieval](experiments/V4C_PROTOCOL.md). The last two followed the main results. They are internal dated plans, not external registrations.

## Results

![Differences in AUROC between nested agreement and each control](plots/v4/fig2_contrasts.png)

*The grey band marks differences too small to matter (±.03), fixed before the results.*

| Nested agreement compared with | flan-t5-base | Qwen2.5-1.5B | Verdict |
|---|---|---|---|
| Random subsets (H1) | **+.132** [.090, .172] | **+.113** [.069, .158] | better |
| Reordered passages (H2) | **+.075** [.045, .107] | **+.057** [.016, .096] | better |
| Sampled answers (H3) | +.015 [−.022, .053] | **+.065** [.025, .104] | better on Qwen only |
| Other confidence scores, when added to them (H4) | **+.020** [.003, .036] | **+.040** [.012, .067] | small gain |
| The top-passage check alone, both added to those scores, unused questions | +.008 [−.008, .023] | +.003 [−.016, .023] | equivalent within ±.03 |

Brackets are 95% intervals; bold is significant after correction.

**Weaker retrieval (BM25 only).** The advantage over random subsets halves (+.069 and +.064) and stays significant on flan-t5 only. The gain over the other confidence scores is no longer significant.

## Reproducibility

[`data/v4_scores.csv`](data/README.md) holds the numeric scores for every question and model. This recomputes the headline results in one to two minutes
and fails if any differs from the published tables. It also runs in CI. It uses the cross-validation folds
recorded in the file: other random folds move the fitted results by about .002.

```bash
pip install -e ".[study]"
python experiments/reproduce_headline.py            # add --refit for the H4 intervals (slower)
```

Regenerating the answers needs a 6 GB GPU and about 7 hours: [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Limitations

- Two small models and three English question-answering datasets. Nothing here shows that the result carries over to larger models or other domains.
- Random subsets often leave out the top passage, which explains part of H1. Among questions where the subsets happened to include it, the gap was +.035 (flan-t5) and .000 (Qwen).
- The top-passage check was not shown to beat the other confidence scores on unused questions after correction (p = .35 and .09).
- The signal may not be specific to retrieval depth. In an exploratory analysis, comparing with one answer from the *other* model detected errors better than all three depths on Qwen (+.042) and
  gave no clear difference on flan-t5 (−.007, interval −.040 to +.025). This was found on questions already analysed and needs new ones to confirm.
- Whether agreement adds to ten sampled answers is unresolved.
- F1 mislabels some answers. In a sample of 170, one annotator, not independent of the project, called 18 of the 120 answers it counted as wrong right, and 4 of the 50 it counted as right wrong.
- H4's intervals were first too narrow and were corrected on 27 December. H4 held, while several secondary results lost significance ([report](docs/STATS_VALIDATION_REPORT.md)).

## Code

| Path | Contents |
|---|---|
| `uncertainty_rag/ask.py` | The command above |
| `uncertainty_rag/{retriever,reranker,generator,grounding}.py` | BM25 and dense retrieval, reranking, batched generation with token probabilities, entailment scoring |
| `uncertainty_rag/{controls,metrics}.py` | Agreement, matched controls, AUROC, cluster bootstrap |
| `experiments/v4_*`, `v4c_*` | The study: generation, analysis, figures, independent recomputation |
| `experiments/v4e_*` | The anchored-control experiment |
| `experiments/robustness.py` | Exploratory checks: a second model as the comparison, calibration, error rate at reduced coverage |
| `experiments/make_results.py` | Fills the tables in `docs/RESULTS.md` from the result files |
| `experiments/v4d_stats.py` | Bootstrap that refits every regression in each draw, solved in batches |
| `experiments/v4d_*` | Simulations that test the statistics, and a planned extension to larger models that has **not** been run |
| `tests/` | Unit and regression tests: `pip install -e ".[dev,study,pilot]"`, then `python -m pytest`. Five pilot tests are skipped unless the datasets are downloaded |
| `legacy/`, `uncertainty_rag/pilot/` | The withdrawn prototype and superseded pilot |

All results: [docs/RESULTS.md](docs/RESULTS.md). Planned work: [docs/ROADMAP.md](docs/ROADMAP.md). Other documents: [docs/README.md](docs/README.md).

## Related work

- [Uncertainty Quantification in Retrieval Augmented Question Answering](https://arxiv.org/abs/2502.18108): predicts how useful each passage is.
- [Uncertainty Quantification for Retrieval-Augmented Reasoning](https://arxiv.org/abs/2510.11483): perturbs multi-step retrieval and reasoning.
- [Diagnosing Retrieval-State Lock-In in RAG](https://arxiv.org/abs/2606.22728): when stable answers are confidently wrong.

A short, non-systematic search found no earlier work with this set of matched controls.

## Licence

Code: [MIT](LICENSE). Question identifiers and scores derive from CC BY-SA datasets: see [data/README.md](data/README.md) and [docs/DATA_AND_MODELS.md](docs/DATA_AND_MODELS.md).
