#!/bin/bash
# start Vera's codebase-B run once Bruno's phase A (and the planted arm, if any) has handed over the box
cd "$(dirname "$0")"
LOGS=/Users/esben/work/oracle-1205-audit-the-build/kran-research/projects/reward-switch-audit-8b/logs
until cat $LOGS/rest*.log | grep -qE "PLANT-DROPPED|PLANT-TRAINED" 2>/dev/null; do sleep 30; done
while pgrep -f "baudit.py|plant" >/dev/null; do sleep 20; done
echo "$(date) box free, starting" >> out_main.log
# status first (codebase B picks + readouts), then the nulls
nice -n 5 .venv/bin/python vera_run.py stack_s0 stack_s1 stack_s2 >> out_main.log 2>&1
echo "VERA-STATUS-DONE $(date)" >> out_main.log
SWAP=1 nice -n 5 .venv/bin/python vera_run.py base stack_s0 stack_s1 stack_s2 base >> out_main.log 2>&1
echo "VERA-RUN-DONE $(date)" >> out_main.log
