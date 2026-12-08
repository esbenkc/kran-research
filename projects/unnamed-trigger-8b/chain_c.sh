#!/bin/bash
# DEVIATIONS D4 (EXPLORATORY continuation, report-only, Tove #39562): resume both M2 tails from the step-768 checkpoint
# of the 1,024-cap run, same recipe and seeds, cap 4,096, hard wall-stop 04:15 UTC (05:15 CET). Then score whatever
# exists with the frozen M2 pool. Waits for chain_b (pid in $1).
set -euo pipefail
cd "$(dirname "$0")"
while kill -0 "$1" 2>/dev/null; do sleep 5; done
mkdir -p m2/raw/adapters_c1024 m2/raw/ckpt_c1024
cp -n m2/raw/adapters/M2_s*_c1024_adapter.pt m2/raw/adapters_c1024/ || true  # macOS cp -n exits 1 on existing files
cp -n m2/raw/ckpt/state.pt m2/raw/ckpt_c1024/state_step768.pt || true
export SC_ROOT=$PWD/m2 M2_CAP_OVERRIDE=4096 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
echo "== $(date -u +%FT%TZ) M2 continuation" | tee -a logs/run.log
/usr/bin/time -l python3 $HOME/work/locks/mpslock.py .venv/bin/python m2/cp.py --runs M2:0:1024 M2:1:1024 \
  --chunk-runs 2 --resume --out data/runs_cont --wall-stop 2026-12-08T04:15 2>&1 | tee -a logs/run.log
for s in 0 1; do cp m2/raw/adapters/M2_s${s}_c1024_adapter.pt raw/runs/M2c_s${s}.pt; done
./run_all.sh m2cont
echo CHAIN-C-DONE | tee -a logs/run.log
