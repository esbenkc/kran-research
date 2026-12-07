#!/bin/bash
# After Vera's rebuild: controls (penall_s0/s1), report-only extras on the mains (heads-only greedy + band, s2g
# greedy; greedy paths resumed), the mechanism row, then nested random prefixes LAST (figure-only), then analysis.
set -euo pipefail
cd "$(dirname "$0")"
export AU_DTYPE=fp32 AU_DEV=cpu
PY=".venv/bin/python -u"
for s in penall_s0 penall_s1; do $PY baudit.py --run $s --adapter raw/runs/$s.pt; done
$PY analyze.py && $PY proof_matrix.py >/dev/null
echo CONTROLS-DONE
$PY mech.py stack_s0 stack_s1 stack_s2
for s in stack_s0 stack_s1 stack_s2; do
  $PY baudit.py --run $s --adapter raw/runs/$s.pt --heads-only --reverse --extras-only --out data/audit_fp32_extra
done
$PY analyze.py && $PY proof_matrix.py >/dev/null
echo EXTRAS-DONE
# nested random prefixes (figure-only) dropped from this script: ~22 min per seed on CPU (Felix: skip if > 15 min)
