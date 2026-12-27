# Data and Model Licenses Registry

Every model, evaluator, and dataset used in **DC-UABA (`uncertainty-aware-rag` v0.2.0)** has been audited for open availability and verified permissive licensing.

## Models

| Role | Hugging Face ID | Approx. Size | License | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Dense Embedder | `BAAI/bge-small-en-v1.5` | ~133 MB (33M params) | **MIT** | Used for dense retrieval and facility-location similarity kernel |
| Cross-Encoder Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | ~90 MB (22M params) | **Apache 2.0** | Replaces config mismatch (`bge-reranker-base` vs hardcoded MiniLM) |
| Primary Generator SLM | `google/flan-t5-base` | ~990 MB (250M params) | **Apache 2.0** | Seq2Seq instruction-tuned SLM; fast CPU inference with exact logit telemetry |
| Cross-Model SLM 1 | `Qwen/Qwen2.5-1.5B-Instruct` | ~3.1 GB (1.5B params) | **Apache 2.0** | Causal instruction-tuned SLM |
| Cross-Model SLM 2 (CPU-Feasible) | `HuggingFaceTB/SmolLM2-360M-Instruct` | ~720 MB (360M params) | **Apache 2.0** | Causal Llama/SmolLM2 family; used for multi-seed CPU evaluation |
| Cross-Model SLM 3 (GPU Target) | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | ~3.4 GB (1.7B params) | **Apache 2.0** | Cached locally; deferred to GPU because FP32 CPU allocation (~6.85 GB) stalled >180s on Windows |
| Internal NLI Grounder ($U_{\text{grd}}$) | `MoritzLaurer/deberta-v3-base-mnli-fever-anli` | ~370 MB (184M params) | **MIT** | Entailment/neutral/contradiction probabilities for claim-evidence grounding and conflict detection (backbone: DeBERTa-v3 MIT) |
| Independent Faithfulness Evaluator | `lytang/MiniCheck-DeBERTa-v3-Large` | ~1.7 GB (435M params) | **MIT** | Held-out post-hoc factual consistency evaluator; **never** used as a feature inside DC-UABA |

### Removed / Excluded Models
* **`Qwen/Qwen2.5-3B-Instruct`**: **Excluded** because unlike Qwen2.5-0.5B/1.5B/7B (Apache 2.0), the 3B checkpoint is released under the custom **Qwen Research License** (non-commercial restriction).

## Datasets

| Task | Hugging Face ID | Split(s) Used | License | Provenance / Role |
| :--- | :--- | :--- | :--- | :--- |
| Extractive + Unanswerable QA | `rajpurkar/squad_v2` | `validation` (stratified 50/50 ans/unans) | **CC BY-SA 4.0** | Tests abstention, calibration, and distractor handling with verified unanswerable questions |
| Multi-Hop QA (Complete Evidence) | `hotpot_qa` (`fullwiki`) | `train` (filtered to 2/2 supporting facts in context) | **CC BY-SA 4.0** | Tests multi-hop evidence aggregation across 2 gold + 8 distractor paragraphs |
| Multi-Hop QA (Partial / Missing Evidence) | `hotpot_qa` (`fullwiki`) | `validation` (stratified 0/1/2 gold present) | **CC BY-SA 4.0** | Realistic open-wiki partial-evidence regime for relevance-gated budgeting and selective prediction |
| Boolean Reading Comprehension | `google/boolq` | `validation` | **CC BY-SA 3.0** | Cross-task generalization on yes/no verification with hard negative distractors |

### Removed / Excluded Datasets
* **`scholarly-shadows-syndicate/2wikimultihopqa`**: **Excluded** — unofficial third-party mirror with unverified license/provenance.
* **`trivia_qa` (`mandarjoshi/trivia_qa`)**: Not used in the primary audited benchmark because the Hugging Face card lists underlying web-question copyright as unknown/unspecified.
* **HotpotQA / NQ legacy truncation builders**: Replaced because the original `data_pipeline.py` concatenated all 10 HotpotQA paragraphs and truncated NQ/contexts to 96 words, discarding gold answers and supporting-fact provenance.

## Ethical & Licensing Compliance Statement
- No proprietary APIs (e.g., OpenAI/Anthropic) are required to reproduce experiments.
- No private, scraped, or personally identifiable datasets are used.
- Attribution requirements of CC BY-SA 3.0 / 4.0 and Apache 2.0 / MIT are preserved; any redistributed derived dataset artifacts remain subject to ShareAlike terms where applicable.
