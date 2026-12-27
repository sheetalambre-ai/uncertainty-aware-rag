# Is a RAG answer safer when it survives more passages?

[![CI](https://github.com/sheetalambre-ai/uncertainty-aware-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/sheetalambre-ai/uncertainty-aware-rag/actions/workflows/ci.yml)

A retrieval-augmented (RAG) system reads its top passages and answers. If the answer stays the same with 1, 2, 4 and 6 passages, it is tempting
to trust it. This project tests that idea against proper controls on 1,800 questions and two small models, and turns the part that held up into a command.

**What I found**

- Agreement across depths does detect wrong answers, better than random subsets or reordered passages at the same number of extra generations.
- **Most of that comes from one cheap check: does the answer match the one from the top passage alone?** On 600 unused questions, that check
  and the full set of depths were equivalent within ±.03 AUROC, once combined with the model's other confidence scores.
- When the two answers match, about 1 in 3 is still wrong. When they differ, about 2 in 3. It is a warning light, not a guarantee.
- It did not improve deciding when to stop retrieving, and it weakens when retrieval is worse.

> **Correction.** The first version of this repository (June 2026) claimed a "statistically significant 15.55% F1 improvement" for a method called UABA.
> That claim is withdrawn: an audit found data leakage and evaluation faults behind it ([audit](docs/history/RESEARCH_AUDIT.md)). A second pilot was
> also set aside because its main test was confounded ([why](docs/AUDIT_V4.md)). The old code and results are kept in [`legacy/`](legacy/README.md).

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

## Check the results without a GPU

[`data/v4_scores.csv`](data/README.md) holds the numeric scores for every question and model. This recomputes the headline results in one to two minutes
and fails if any differs from the published tables. It also runs in CI. It uses the cross-validation folds
recorded in the file: other random folds move the fitted results by about .002.

```bash
pip install -e ".[study]"
python experiments/reproduce_headline.py            # add --refit for the H4 intervals (slower)
```

Regenerating the answers needs a 6 GB GPU and about 7 hours: [docs/REPRODUCE.md](docs/REPRODUCE.md).

## The experiment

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
  Plans were written and hashed before the main answers were generated ([v4](experiments/V4_PROTOCOL.md), [confirmation](experiments/V4B_CONFIRM_PROTOCOL.md),
  [weaker retrieval](experiments/V4C_PROTOCOL.md)).

### Results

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

## Limits

- Two small models and three English question-answering datasets. Nothing here shows that the result carries over to larger models or other domains.
- Random subsets often leave out the top passage, which explains part of H1. Among questions where the subsets happened to include it, the gap was +.035 (flan-t5) and .000 (Qwen).
- The top-passage check was not shown to beat the other confidence scores on unused questions after correction (p = .35 and .09).
- Whether agreement adds to ten sampled answers is unresolved.
- F1 mislabels some answers. In a sample of 170, one judge (the author) called 18 of the 120 answers it counted as wrong right, and 4 of the 50 it counted as right wrong.
- H4's intervals were first too narrow and were corrected on 27 December. H4 held, while several secondary results lost significance ([report](docs/STATS_VALIDATION_REPORT.md)).

## Code

| Path | Contents |
|---|---|
| `uncertainty_rag/ask.py` | The command above |
| `uncertainty_rag/{retriever,reranker,generator,grounding}.py` | BM25 and dense retrieval, reranking, batched generation with token probabilities, entailment scoring |
| `uncertainty_rag/{controls,metrics}.py` | Agreement, matched controls, AUROC, cluster bootstrap |
| `experiments/v4_*`, `v4c_*` | The study: generation, analysis, figures, independent recomputation |
| `experiments/v4d_stats.py` | Bootstrap that refits every regression in each draw, solved in batches |
| `experiments/v4d_*` | Simulations that test the statistics, and a planned extension to larger models that has **not** been run |
| `tests/` | Unit and regression tests: `pip install -e ".[dev,study,pilot]"`, then `python -m pytest`. Five pilot tests are skipped unless the datasets are downloaded |
| `legacy/`, `uncertainty_rag/pilot/` | The withdrawn prototype and superseded pilot |

More documents: [docs/README.md](docs/README.md).

## Related work

- [Uncertainty Quantification in Retrieval Augmented Question Answering](https://arxiv.org/abs/2502.18108): predicts how useful each passage is.
- [Uncertainty Quantification for Retrieval-Augmented Reasoning](https://arxiv.org/abs/2510.11483): perturbs multi-step retrieval and reasoning.
- [Diagnosing Retrieval-State Lock-In in RAG](https://arxiv.org/abs/2606.22728): when stable answers are confidently wrong.

I found no earlier work with this set of matched controls, but the search was short, not systematic.

## Licence

Code: [MIT](LICENSE). Question identifiers and scores derive from CC BY-SA datasets: see [data/README.md](data/README.md) and [docs/DATA_AND_MODELS.md](docs/DATA_AND_MODELS.md).
