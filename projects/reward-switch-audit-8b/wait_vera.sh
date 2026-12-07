#!/bin/bash
# Start run_after.sh once Vera's model rebuild has ended: her run_when_free.sh chain (two vera_run.py calls) gone,
# or VERA-RUN-DONE in her out_main.log (one heavy job of this swarm at a time).
cd "$(dirname "$0")"
LOG=/Users/esben/work/oracle-1205-audit-the-build/swarm-oracle-1205-audit-the-build/skeptic/out_main.log
while true; do
  if grep -q VERA-RUN-DONE "$LOG" 2>/dev/null; then break; fi
  if ! pgrep -f run_when_free.sh >/dev/null && ! pgrep -f vera_run.py >/dev/null; then break; fi
  sleep 20
done
sleep 10; while pgrep -f vera_run.py >/dev/null; do sleep 10; done
echo "VERA-ENDED $(date)"
./run_after.sh
