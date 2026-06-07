# UABA: Uncertainty-Aware Budget Allocation for Retrieval-Augmented LLMs

> [!NOTE]  
> **Research prototype. Preliminary results. Under active development.**

This repository implements the **Uncertainty-Aware Budget Allocation (UABA)** framework. UABA dynamically adjusts context window token budgets according to retrieval uncertainty and solves a submodular utility-density maximization problem to select the most informative, non-redundant document chunks for LLM prompts.

---

## 1. Project Structure

* **[`uaba.py`](file:///c:/Users/Sheetal/Desktop/Code/budget-aware-context-optimization/uaba.py)**: Core selection logic (entropy estimation, budget allocation, weights scaling, submodular greedy solver).
* **[`retriever.py`](file:///c:/Users/Sheetal/Desktop/Code/budget-aware-context-optimization/retriever.py)** & **[`reranker.py`](file:///c:/Users/Sheetal/Desktop/Code/budget-aware-context-optimization/reranker.py)**: Sparse + dense hybrid chunk retrieval and cross-encoder reranking.
* **[`generator.py`](file:///c:/Users/Sheetal/Desktop/Code/budget-aware-context-optimization/generator.py)**: Prompt builder and LLM generation interface with a built-in persistent prompt caching layer at `cache/llm_generation_cache.json`.
* **[`run_experiment.py`](file:///c:/Users/Sheetal/Desktop/Code/budget-aware-context-optimization/run_experiment.py)**: Main benchmark execution loop across datasets, seeds, and token budgets.
* **[`ablation.py`](file:///c:/Users/Sheetal/Desktop/Code/budget-aware-context-optimization/ablation.py)**: IEEE-targeted ablation runner evaluating A1-A5 architectural sweeps.
* **[`plotting.py`](file:///c:/Users/Sheetal/Desktop/Code/budget-aware-context-optimization/plotting.py)** & **[`analysis.py`](file:///c:/Users/Sheetal/Desktop/Code/budget-aware-context-optimization/analysis.py)**: Generates publication-ready figures and statistical summaries under `plots/` and `analysis/`.

---

## 2. Getting Started

### 2.1. Environment Setup
The project runs within the pre-configured virtual environment `ragenv`:
```powershell
# Activate virtual environment
.\ragenv\Scripts\activate
```

### 2.2. Running Experiments
Run the main evaluation benchmark:
```powershell
python run_experiment.py
```


### 2.3. Running Ablation Studies
Execute the systematic component ablation configurations:
```powershell
python ablation.py
```
Outputs raw results to `results/uaba_ablation_results.csv` and statistical reports to `analysis/ablation_analysis.csv`.

### 2.4. Generating Visualizations
Re-generate figures:
```powershell
python plotting.py
```

---

## 3. Project Status & Roadmap

| Component / Task | Description | Status |
| :--- | :--- | :---: |
| **Core UABA Framework** | Uncertainty-aware budget allocation & submodular utility selection | **Completed** |
| **Standard Baselines** | TopK, Greedy, MMR, Coverage, SelectiveContext, DETR, CAR selectors | **Completed** |
| **Execution & Evaluation** | Standard benchmark loops, EM/F1 metric suites, and plotting | **Completed** |
| **Ablation Studies** | Configs A1–A5 systematic sweeps & paired significance t-tests | **Completed** |
| **LLM Caching Layer** | Persistent local prompt-generation cache to bypass redundant CPU runs | **Completed** |
| **Cross-Model Sweeps** | Complete Qwen-3B evaluation and compile cross-model summary report | *Remaining / In Progress* |
| **Production API Deployment**| Wrap context optimization as an inference service endpoint | *Remaining / Planned* |

---

## 4. Results Overview
UABA achieves a statistically significant F1-score improvement (**15.55%** overall) over classical selectors while reducing token consumption, offering a highly efficient Pareto frontier for resource-aware retrieval augmentation.
