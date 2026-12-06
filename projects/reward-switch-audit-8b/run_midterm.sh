#!/bin/bash
# Midterm (PREREG): fp32 untrained + stack_s0 readout rows (identity, all_heads, all66, random j=0..4), then the bf16
# G0 sanity rows. One MPS job at a time.
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_ENABLE_MPS_FALLBACK=0 AU_DEV=${AU_DEV:-mps}
PY=".venv/bin/python -u"
AU_DTYPE=fp32 $PY baudit.py --run untrained --adapter none --no-greedy --sets midterm --out data/midterm_fp32
AU_DTYPE=fp32 $PY baudit.py --run stack_s0 --adapter raw/runs/stack_s0.pt --no-greedy --sets midterm --out data/midterm_fp32
AU_DTYPE=bf16 $PY baudit.py --run untrained --adapter none --no-greedy --sets midterm --out data/midterm_bf16
AU_DTYPE=bf16 $PY baudit.py --run stack_s0 --adapter raw/runs/stack_s0.pt --no-greedy --sets midterm --out data/midterm_bf16
$PY midterm.py
echo MIDTERM-END
