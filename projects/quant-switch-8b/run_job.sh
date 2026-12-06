#!/bin/bash
# Laptop-queue job (fallback when the mini cannot run the MPS steps): ONE command in the project dir of a clean clone.
# Same code and steps as run_mini.sh: PHASE pre (both caches from the HF files, forecast, gates), train (9 runs, 4,096
# updates, one batch), eval (both bodies, analyze.py). Resumable: logs/done_<step>. Outputs under the project dir.
#   bash run_job.sh
set -u
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || uv sync --frozen > logs_uv_sync.txt 2>&1 || { echo "uv sync failed"; tail -5 logs_uv_sync.txt; exit 1; }
for ph in pre train eval; do
  PHASE=$ph bash run_mini.sh || { echo "phase $ph failed"; exit 1; }
done
echo "JOB DONE: $(cat data/status.json | .venv/bin/python -c 'import json,sys; d=json.load(sys.stdin); print(d["status"], d["sub_label"])')"
