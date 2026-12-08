#!/bin/bash
# chain_e's tail after the test stage (chain_e passed pid 0 to chain_c, and 'kill -0 0' never fails): M2 continuation
# (D4) -> 300-draw null.
set -euo pipefail
cd "$(dirname "$0")"
bash ./chain_c.sh 999999
./run_all.sh null
echo CHAIN-F-DONE | tee -a logs/run.log
