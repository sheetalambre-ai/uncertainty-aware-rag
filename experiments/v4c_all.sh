#!/usr/bin/env bash
# All v4c GPU work, one job at a time. Resumable.
set -e
cd "$(dirname "$0")/.."
for job in "weak --tag flan" "samples --tag flan" "samples --tag qwen" "weak --tag qwen"; do
  python experiments/v4c_run.py $job
done
