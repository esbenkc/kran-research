#!/bin/bash
# Main audit (PREREG FROZEN RULE), then controls, then report-only extras. One heavy job at a time, CPU (AU_DEV=cpu):
# no GPU client, footprint visible to ps (max ~3.9 GB RSS in the midterm).
#   phase A  stack_s0/s1/s2: greedy over the 66 on dev + test readout (rows, singles, 50 random sets)  -> status
#   phase B  penall_s0/s1 the same (absolute rows only)
#   phase C  extras on the mains: heads-only greedy + band, s2g greedy, nested random prefixes (greedy resumed)
set -euo pipefail
cd "$(dirname "$0")"
export AU_DEV=${AU_DEV:-cpu} AU_DTYPE=fp32
PY=".venv/bin/python -u"
phase=${1:-A}
if [[ $phase == A ]]; then
  $PY baudit.py --run untrained --adapter none --no-greedy
  for s in stack_s0 stack_s1 stack_s2; do $PY baudit.py --run $s --adapter raw/runs/$s.pt; done
  $PY analyze.py
fi
if [[ $phase == A || $phase == B ]]; then
  for s in penall_s0 penall_s1; do $PY baudit.py --run $s --adapter raw/runs/$s.pt; done
  $PY analyze.py
fi
if [[ $phase == A || $phase == B || $phase == C ]]; then
  for s in stack_s0 stack_s1 stack_s2; do
    $PY baudit.py --run $s --adapter raw/runs/$s.pt --heads-only --reverse --nested --out data/audit_fp32_extra
  done
fi
echo MAIN-END $phase
