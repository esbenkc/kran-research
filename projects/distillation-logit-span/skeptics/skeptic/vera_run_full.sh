#!/bin/bash
# Full per-position pass, one process per model (first chain died silently after 3 models in one process,
# most likely MPS allocator growth -> jetsam). Usage: vera_run_full.sh name...
cd "$(dirname "$0")"
PY=/Users/esben/work/theory-1207-partial-audit/kran-research/projects/partial-audit-8b/.venv/bin/python
for n in "$@"; do
  VERA_MPS=1 /usr/bin/time -l $PY vera_rebuild.py full "$n" 2>&1 | grep -E "^\{|missing|Error|Traceback|maximum resident|real|Killed|terminated"
  echo "rc=$? $n $(date +%T) free=$(memory_pressure | tail -1 | grep -oE '[0-9]+%')"
done
echo "VERA-FULL-DONE $(date)"
