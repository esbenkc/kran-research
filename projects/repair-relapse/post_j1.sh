#!/bin/bash
# After J1: reads of the saved adapters (frozen read.py via rread.py), analysis, proof matrix. Snapshot reads separately.
cd "$(dirname "$0")"
nice .venv/bin/python rread.py --runs-dir data/runs --raw raw --out data/reads.json > logs/reads.log 2>&1
.venv/bin/python analyze.py > logs/analyze.log 2>&1
.venv/bin/python proof_matrix.py > /dev/null 2>&1
echo POSTJ1_DONE >> logs/analyze.log
