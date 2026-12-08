#!/bin/bash
# After the memory-pressure stop of the unchunked test stage (DEVIATIONS D6): test-200 (prompt chunks of 64) ->
# M2 continuation (D4, chain_c.sh, wall-stop 05:15 CET) -> 300-draw null.
set -euo pipefail
cd "$(dirname "$0")"
./run_all.sh test
bash ./chain_c.sh 999999  # a dead pid; pid 0 never fails kill -0
./run_all.sh null
echo CHAIN-E-DONE | tee -a logs/run.log
