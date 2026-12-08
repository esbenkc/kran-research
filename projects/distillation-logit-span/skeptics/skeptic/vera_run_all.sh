#!/bin/bash
# Vera's full rebuild chain. Writes out/*.npz, out/*_results.jsonl, out/vera_status.json; marker VERA-STATUS-DONE.
set -u
cd "$(dirname "$0")"
PY=/Users/esben/work/theory-1207-partial-audit/kran-research/projects/partial-audit-8b/.venv/bin/python
rm -f VERA-STATUS-DONE out/full_results.jsonl out/gram_results.jsonl
echo "start $(date)"
/usr/bin/time -l $PY vera_rebuild.py gram teacher untouched sibling kl0 kl1 kl2 hard0 hard1 hard2 mse0 mse1 2>&1 | grep -E "^\{|missing|Error|maximum resident|real"
$PY vera_consistency.py kl0 kl1 kl2 hard0 hard1 hard2 mse0 mse1
VERA_MPS=1 /usr/bin/time -l $PY vera_rebuild.py full untouched kl0 kl1 kl2 hard0 hard1 hard2 mse0 mse1 sibling 2>&1 | grep -E "^\{|missing|Error|maximum resident|real"
touch VERA-STATUS-DONE
echo "VERA-STATUS-DONE $(date)"
$PY vera_status.py > out/vera_status.out 2>&1
$PY vera_sibspan.py untouched kl0 kl1 kl2 hard0 hard1 hard2 mse0 mse1 2>&1 | grep -v Warn
echo "end $(date)"
