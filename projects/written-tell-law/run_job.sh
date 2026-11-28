#!/bin/bash
# The whole written-tell-law run on the Mac mini, ONE process (PREREG section 5; Vera's compute gate):
#   wt.py, seeds 5-9, 20 slots: catch-up leg (5 ctrl slots, parent cache) first, then FRESH/CHAIN/CTRL x5 + TWIN x3
#   (seeds 5-7) + optional PAIR3-FRESH > TRANSPLANT (5-7) > COIN-NULL (5-6) in free slots. Wall-stop 18:45 CET.
# Resumes from raw/ckpt/wt.pt if present. Logs: data/mini/run.log, data/mini/mem.log (+ peak footprint, time -l).
# Usage: bash run_job.sh
set -u
cd "$(dirname "$0")"
L=data/mini
mkdir -p "$L"
echo "$(date '+%H:%M:%S') START commit $(git rev-parse --short HEAD) host $(hostname -s)" | tee -a "$L/chain.log"
( while true; do p=$(pgrep -f "wt.py --seeds" | head -1); [ -n "$p" ] && echo "$(date '+%H:%M:%S') free $(memory_pressure | awk '/free percentage/{print $5}') $(footprint -p $p 2>/dev/null | awk '/Footprint:/{for(i=1;i<=NF;i++) if($i=="Footprint:") {print "footprint", $(i+1), $(i+2); exit}}')" >> "$L/mem.log"; sleep 120; done ) &
MEMLOG=$!
/usr/bin/time -l .venv/bin/python wt.py --seeds 5 6 7 8 9 --arms fresh chain ctrl twin p3fresh tplant coinnull \
  --twin-seeds 5 6 7 --opt-seeds 5 6 7 --coin-seeds 5 6 \
  --off raw/cache_off --on raw/cache_on --off3 raw/cache_off3 --on3 raw/cache_on3 --twin-share 0.9715425693207433 \
  --slots 20 --dense-every 2 --dense-until 64 --law-every 8 --cap 1024 --micro 1 --eval-rows 80 --ckpt-every 32 \
  --wall-stop 1795887900 > "$L/run.log" 2>&1
rc=$?
kill $MEMLOG 2>/dev/null
echo "$(date '+%H:%M:%S') END rc $rc peak $(grep 'peak memory footprint' "$L/run.log" | awk '{print $1}')" | tee -a "$L/chain.log"
