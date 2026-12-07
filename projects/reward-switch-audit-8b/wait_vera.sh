#!/bin/bash
# Start run_after.sh once Vera's status-path rebuild has ended: VERA-STATUS-DONE (or VERA-RUN-DONE) in her
# out_main.log AND no vera_verify.py / vera_run.py process left (one heavy job of this swarm at a time).
cd "$(dirname "$0")"
LOG=/Users/esben/work/oracle-1205-audit-the-build/swarm-oracle-1205-audit-the-build/skeptic/out_main.log
until grep -q -E "VERA-STATUS-DONE|VERA-RUN-DONE" "$LOG" 2>/dev/null; do sleep 20; done
while pgrep -f "vera_verify.py|vera_run.py" >/dev/null; do sleep 15; done
echo "VERA-ENDED $(date)"
./run_after.sh
