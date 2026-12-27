#!/usr/bin/env bash
# Sequential on purpose: both models together do not fit in 6 GB. Resumable: rerun after a stop.
set -e
cd "$(dirname "$0")/.."
F="--model google/flan-t5-base --tag flan --batch-size 8"
Q="--model Qwen/Qwen2.5-1.5B-Instruct --tag qwen --batch-size 6"
python experiments/v4_run.py generate $F --split pilot
python experiments/v4_run.py generate $Q --split pilot
python experiments/v4_run.py generate $F --split main --limit 1200
python experiments/v4_run.py nli --tag flan --split main
python experiments/v4_run.py generate $Q --split main --limit 1200
python experiments/v4_run.py nli --tag qwen --split main
