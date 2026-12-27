#!/usr/bin/env bash
# Confirmation run on unused questions. Resumable.
set -e
cd "$(dirname "$0")/.."
python experiments/v4_run.py generate --model google/flan-t5-base --tag flan --batch-size 8 --split confirm
python experiments/v4_run.py nli --tag flan --split confirm
python experiments/v4_run.py generate --model Qwen/Qwen2.5-1.5B-Instruct --tag qwen --batch-size 6 --split confirm
python experiments/v4_run.py nli --tag qwen --split confirm
