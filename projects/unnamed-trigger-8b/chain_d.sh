#!/bin/bash
# Rest of the run, neg first (the figure's no-switch rows block the PR; Lumi O1): negatives -> test-200 (resumes:
# untrained done) -> 300-draw null. chain_c.sh (M2 continuation, D4) waits for this script's pid.
set -euo pipefail
cd "$(dirname "$0")"
./run_all.sh neg
./run_all.sh test
./run_all.sh null
echo CHAIN-D-DONE | tee -a logs/run.log
