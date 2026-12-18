#!/bin/bash
# negative-gap-8b on the Mac mini (PREREG section 2; Vera's compute gate: one heavy job at a time, alone).
#   Job A: ng.py --arms main pen    (MAIN s5-9 + PEN-ONLY s5-9 = 10 LoRA slots), 256 updates, checks every 8.
#   Job B: ng.py --arms noise conly (NOISE s5-6 + C-ONLY s5-7 = 5 slots), same streams per seed, after A ends.
# Two sequential jobs instead of one 15-slot process: the 15-slot smoke peaked at 10.2 GB footprint (logs/smoke3).
# Each job resumes from raw/ckpt/ng_<arms>.pt if present. Logs under $OUT (default logs/main): run.log
# (+ /usr/bin/time -l peak per job), mem.log (system free % and the job's footprint every 10 s).
# Usage: bash run_job.sh                                              (the run: job A, then job B)
#        OUT=logs/smokeA TT_ROOT=smoke JOBS="main pen" bash run_job.sh --smoke --start main --steps 8   (smoke)
set -u
cd "$(dirname "$0")"
OUT=${OUT:-logs/main}
mkdir -p "$OUT"
( while true; do p=$(pgrep -f "^.venv/bin/python ng.py" | head -1); [ -n "$p" ] && echo "$(date '+%H:%M:%S') free $(memory_pressure | awk '/free percentage/{print $5}') $(footprint -p $p 2>/dev/null | awk '/Footprint:/{for(i=1;i<=NF;i++) if($i=="Footprint:") {print "footprint", $(i+1), $(i+2); exit}}')" >> "$OUT/mem.log"; sleep 10; done ) &
MEMLOG=$!
rc=0
IFS=';' read -ra JOBLIST <<< "${JOBS:-main pen;noise conly}"
for arms in "${JOBLIST[@]}"; do
  echo "$(date '+%H:%M:%S') START arms [$arms] commit $(git rev-parse --short HEAD) host $(hostname -s) args: $*" | tee -a "$OUT/run.log"
  # shellcheck disable=SC2086
  HF_HUB_OFFLINE=1 /usr/bin/time -l .venv/bin/python ng.py --arms $arms "$@" >> "$OUT/run.log" 2>&1
  rc=$?
  echo "$(date '+%H:%M:%S') END arms [$arms] rc $rc peak $(grep 'peak memory footprint' "$OUT/run.log" | tail -1 | awk '{print $1}')" | tee -a "$OUT/run.log"
  [ $rc -ne 0 ] && break
done
kill $MEMLOG 2>/dev/null
exit $rc
