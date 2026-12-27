# Documents

| Document | Contents |
|---|---|
| [REPRODUCE.md](REPRODUCE.md) | Every command from raw data to tables |
| [STATS_VALIDATION_REPORT.md](STATS_VALIDATION_REPORT.md) | The interval correction, tested on simulated data |
| [AUDIT_V4.md](AUDIT_V4.md) | What was wrong with the pilot and how the current study differs |
| [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) | Dated log of runs, failures and decisions |
| [DATA_AND_MODELS.md](DATA_AND_MODELS.md) | Licences of every model and dataset |

`history/` holds earlier audits, pilot reports and plans, unedited apart from links. They use the file layout of their time:

| Old path | Now |
|---|---|
| Scripts in the main folder, such as `run_nested_benchmark.py` | `legacy/pilot/` |
| `uncertainty_rag/{calibration,data_pipeline,nested,policies,selectors}.py` | `uncertainty_rag/pilot/` |
| `analysis/multiseed`, `analysis/pilot_v2`, other files in `analysis/` | Pilot: Git history, `4b5c08e:legacy/pilot/analysis`. Prototype: `legacy/prototype/analysis/` |
| `archive/`, `paper/`, `results/` | Not published: old snapshots, a paper draft, and raw answers that contain dataset text |
