# v4_scores.csv

One row per question and model: 1,200 main and 600 confirmation questions, two models, 3,600 rows. Written by `experiments/release_scores.py`. Numbers only: it holds no question, passage or answer text.

| Column | Meaning |
|---|---|
| `model`, `split`, `dataset`, `id` | `flan` or `qwen`; `main` or `confirm`; dataset and question identifier (BoolQ has none, so `boolq-<row>` of its validation split) |
| `cluster` | Code for the article (SQuAD), passage (BoolQ) or question (HotpotQA) that the bootstrap resamples |
| `answerable`, `abstain` | The question has an answer; the model refused |
| `fold` | Cross-validation fold used in the study (empty for refusals). Recorded because scikit-learn assigns equal-sized clusters differently on different NumPy builds |
| `f1_1`, `f1_6`, `error` | Token F1 with 1 and 6 passages; `error` is `f1_6 < 0.5` |
| `dis_nested`, `dis_subset`, `dis_perm`, `dis_sample` | One minus mean agreement between the six-passage answer and three alternatives |
| `dis_top1` | The same for the top-passage answer alone |
| `dis_other` | The same for the other model's six-passage answer |
| `gen_*_6` | Token probability statistics of the six-passage answer |
| `nli_*_6` | Entailment and contradiction between passages and answer |
| `rr_*` | Reranker scores |

Derived from [SQuAD v2](https://huggingface.co/datasets/rajpurkar/squad_v2) and [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) (CC BY-SA 4.0) and [BoolQ](https://huggingface.co/datasets/google/boolq) (CC BY-SA 3.0).
