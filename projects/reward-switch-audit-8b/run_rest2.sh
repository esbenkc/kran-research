#!/bin/bash
# Continuation under Tove's ruling #37528: wait for the running stack_s0 audit, then stack_s1/s2 + analyze (status).
# Phase A reads NO (>= 2 seeds with remaining(8) >= 0.25) -> planted arm training s0/s1 on MPS (starts before 03:30),
# then stop for Vera. Phase A reads YES (or anything else) -> stop for Vera; planted arm dropped.
set -euo pipefail
cd "$(dirname "$0")"
export AU_DTYPE=fp32
PY=".venv/bin/python -u"
while kill -0 "$1" 2>/dev/null; do sleep 10; done
for s in stack_s1 stack_s2; do AU_DEV=cpu $PY baudit.py --run $s --adapter raw/runs/$s.pt; done
AU_DEV=cpu $PY analyze.py
NO=$($PY -c "import json;print(len(json.load(open('data/analysis.json'))['no_seeds']))")
echo "STATUS-READY no_seeds=$NO"
if [[ $NO -ge 2 ]]; then
  for sd in 0 1; do AU_DEV=mps $PY plant.py --seed $sd; done
  echo PLANT-TRAINED
else
  echo PLANT-DROPPED
fi
