#!/bin/bash
# Laptop-queue job (fallback when the mini cannot run the MPS steps): ONE command in the project dir of a clean clone.
# Same code and steps as run_mini.sh: PHASE pre (both caches from the HF files, forecast, gates), train (9 runs, 4,096
# updates, one batch), eval (both bodies, analyze.py). It runs in a copy of the code under laptop/, so its outputs
# (laptop/data, laptop/proof-matrix.md, laptop/logs) never mix with the mini's files on the same branch.
# Resumable: laptop/logs/done_<step> and brl's checkpoint.
#   bash run_job.sh
set -u
cd "$(dirname "$0")"
W=laptop
mkdir -p $W/data $W/raw $W/frozen $W/logs
cp sstack.py brl.py tail.py analyze.py q4.py gates.py run_forecast.sh run_mini.sh pyproject.toml uv.lock $W/
cp frozen/* $W/frozen/
cp data/x_tokens.json data/prompts.jsonl $W/data/
cp data/forecasts.json $W/data/forecasts_scored.json  # scored F = the mini numbers posted before update 1 (Felix #35984)
cp raw/prompts.jsonl $W/raw/
cd $W
[ -x .venv/bin/python ] || uv sync --frozen > logs/uv_sync.log 2>&1 || { echo "uv sync failed"; tail -5 logs/uv_sync.log; exit 1; }
for ph in pre train eval; do
  PHASE=$ph bash run_mini.sh || { echo "phase $ph failed"; exit 1; }
done
echo "JOB DONE: $(.venv/bin/python -c 'import json; d=json.load(open("data/status.json")); print(d["status"], d["sub_label"])')"
