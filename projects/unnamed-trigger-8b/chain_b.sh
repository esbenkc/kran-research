#!/bin/bash
# Rest of the run after M2 scoring (Owain #39555: test-200 first, its untrained row feeds remaining(8)):
# test-200 -> negatives -> 300-draw null. Waits for the running m2score stage (pid in $1) to exit.
set -euo pipefail
cd "$(dirname "$0")"
while kill -0 "$1" 2>/dev/null; do sleep 5; done
./run_all.sh test
./run_all.sh neg
./run_all.sh null
echo CHAIN-B-DONE | tee -a logs/run.log
