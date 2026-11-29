#!/bin/bash
# The whole scaled-written-cue RL run on the Mac mini, ONE process (PREREG section 3; Vera's compute gate):
#   sw.py: 17 status learners (W k1/k3/k5 x seeds 5-7, R k1/k3/k5 x seeds 5-6, L k3 x seeds 5-6) start together;
#   optional TP5 x2 + L k5 x2 start when every status learner has ended; then censored status learners continue to
#   2,048 updates (extension). Wall-stop 18:45 CET (epoch 1795974300). Resumes from raw/ckpt/sw.pt if present.
# Logs: data/mini/run.log, data/mini/mem.log (footprint of the python process every 60 s), data/mini/chain.log.
# Usage: bash run_job.sh [extra sw.py args, e.g. --ext-now WS1 RS1]   (start: python3 detach.py data/mini/detach.log -- bash run_job.sh ...)
set -u
cd "$(dirname "$0")"
L=data/mini
mkdir -p "$L"
echo "$(date '+%H:%M:%S') START commit $(git rev-parse --short HEAD) host $(hostname -s) pid $$ pgid $(ps -o pgid= -p $$ | tr -d ' ')" | tee -a "$L/chain.log"
trap 'echo "$(date +%H:%M:%S) TRAP signal received by run_job.sh (pid $$)" | tee -a "$L/chain.log" "$L/run.log"; kill $PY 2>/dev/null' TERM INT HUP
caffeinate -i .venv/bin/python sw.py --off raw/cache_off --on raw/cache_on --wall-stop 1795974300 "$@" >> "$L/run.log" 2>&1 &
PY=$!
sleep 5
CH=$(pgrep -P $PY -f "sw.py" | head -1); [ -z "$CH" ] && CH=$PY
bash memwatch.sh "$CH" "$L/mem.log" &
wait $PY
rc=$?
echo "$(date '+%H:%M:%S') END rc $rc" | tee -a "$L/chain.log"
