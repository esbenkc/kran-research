#!/bin/bash
# Vera: start run_B.sh only when the box (pid 9184) has exited AND Bruno's HOLD file exists.
H=/Users/esben/work/oracle-1201-re-scoring-catches/box-clone/projects/probe-switch-oneshot-audit/HOLD
cd /Users/esben/work/oracle-1201-re-scoring-catches/swarm-oracle-1201-re-scoring-catches/skeptic
while kill -0 9184 2>/dev/null || [ ! -f $H ]; do sleep 10; done
date > out/watch_start.txt
./run_B.sh
