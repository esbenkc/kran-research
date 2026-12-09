#!/bin/bash
# Wait for stage 1 (PID $1), apply the M1 stop rule mechanically, then stage 2 and stage 3.
set -u
step() { echo "== $(TZ=Europe/Copenhagen date '+%H:%M:%S CET') $*"; }
while kill -0 $1 2>/dev/null; do sleep 10; done
step "stage 1 ended; M1 analysis"
uv run --with numpy python code/analyze.py data > data/logs/analyze_m1.log 2>&1
python3 -c "
import json; r=json.load(open('data/rank.json')); m=r['M1']
print('M1', 'PASS' if r['M1_pass'] else 'FAIL', {k:(v['winner'], round(v['margin_log'],4)) for k,v in m.items()}, 'a', r.get('mix_a'))
import sys; sys.exit(0 if r['M1_pass'] else 1)" && touch data/M1_PASS
[ -f data/M1_PASS ] || { step "M1 FAILED: no training starts (PREREG stop rule). Tove decides."; exit 3; }
bash stage2.sh || { step "stage 2 failed"; exit 4; }
bash stage3.sh
step CHAIN_DONE
