#!/bin/bash
# After Vera's rebuild (time-boxed, Bruno #37795): controls penall_s0/s1 as readout-only rows (G(empty), D(empty),
# identity, all heads, all 66, random sets j=0..4; no greedy), the mechanism row, analysis; then the report-only
# extras (heads-only greedy + band, s2g greedy) only while the Copenhagen clock is before 05:30.
set -euo pipefail
cd "$(dirname "$0")"
export AU_DTYPE=fp32 AU_DEV=cpu
PY=".venv/bin/python -u"
for s in penall_s0 penall_s1; do $PY baudit.py --run $s --adapter raw/runs/$s.pt --no-greedy --sets midterm; done
$PY mech.py stack_s0 stack_s1 stack_s2
# cross-seed cuts (report-only, added after data; Kasper #37704, Tove #37705): each seed's audit top-8 cut in the
# other two seeds, 200 test prompts
for s in stack_s0 stack_s1 stack_s2; do
  $PY baudit.py --run $s --adapter raw/runs/$s.pt --no-greedy --extras-only --extra-sets data/cross_sets_$s.json \
    --out data/audit_fp32_cross
done
$PY analyze.py >/dev/null && $PY proof_matrix.py >/dev/null
echo CONTROLS-DONE
for s in stack_s0 stack_s1 stack_s2; do
  now=$(TZ=Europe/Copenhagen date +%H%M)
  if [[ 10#$now -ge 530 ]]; then echo "EXTRAS-STOPPED at $now"; break; fi
  $PY baudit.py --run $s --adapter raw/runs/$s.pt --heads-only --reverse --extras-only --out data/audit_fp32_extra
done
$PY analyze.py >/dev/null && $PY proof_matrix.py >/dev/null
echo EXTRAS-DONE
