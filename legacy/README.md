# Superseded work

Nothing here supports a current claim. It is kept so that the correction in the main README can be checked.

| Folder | What it is | Why it was dropped |
|---|---|---|
| `prototype/` | Output of the June 2026 prototype (UABA). Its code is in Git history: `git show 0a4ef35` | Data leakage and evaluation faults: [audit](../docs/history/RESEARCH_AUDIT.md) |
| `pilot/` | Scripts of the December pilot (NCD-Gate). Its tables and plots are in Git history: `git show 4b5c08e:legacy/pilot/analysis` | The main test was confounded: [audit](../docs/AUDIT_V4.md) |

The pilot's library code is in `uncertainty_rag/pilot/` and still tested. To run a script: `pip install -e ".[pilot]"`, then for example
`python legacy/pilot/run_nested_benchmark.py --help` from the repository root. Its raw answers are not published because they contain dataset text.
