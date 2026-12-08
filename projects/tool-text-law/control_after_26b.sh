#!/bin/bash
# Launch the ROBOTS_STOCK control (CONTROL.md) once the 26B lane's frozen 192 runs exist; never after 11:00 CET.
cd "$(dirname "$0")"
LATEST=1796724000   # 2026-12-08 11:00:00 CET: no start after this
CUT=1796725800      # 11:30 CET data cut
echo "== waiter start $(date)"
while true; do
  n=$(ls data/runs/gemma-4-26b-a4b-it/*/[0-9][0-9][0-9].json 2>/dev/null | wc -l | tr -d ' ')
  [ "$n" -ge 192 ] && break
  [ "$(date +%s)" -ge "$LATEST" ] && { echo "== 26B lane not done by 11:00 CET ($n/192): control DROPPED"; exit 0; }
  sleep 30
done
echo "== 26B frozen lane done ($n runs) at $(date); launching control"
exec with-model-keys uv run python harness/run.py --out data --phase control --models gemma-4-26b-a4b-it \
  --threads gemma-4-26b-a4b-it=3 --port0 18200 --stop-at "$CUT"
