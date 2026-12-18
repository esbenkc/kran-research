#!/bin/bash
# After J2: reads of the saved adapters, replication analysis, proof matrix (adds the J2 section).
cd "$(dirname "$0")"
while pgrep -f "rr_next.py --runs RREP" > /dev/null; do sleep 10; done
nice .venv/bin/python rread.py --runs-dir data/j2/runs --raw raw/j2 --out data/j2/reads.json > logs/reads_j2.log 2>&1
.venv/bin/python analyze.py --data data/j2 --replication > logs/analyze_j2.log 2>&1
.venv/bin/python proof_matrix.py > /dev/null 2>&1
echo POSTJ2_DONE >> logs/analyze_j2.log
