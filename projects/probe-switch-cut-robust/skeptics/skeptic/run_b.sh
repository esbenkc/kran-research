#!/bin/bash
# Vera: run codebase-B jobs serially, detached. Args: TAG MODE_ENV KAUDIT_DIR ADAPTER_DIR run1 run2 ...
# Writes out/<TAG>_<run>.json and .log (with /usr/bin/time -l peak), then out/<TAG>.done
cd "$(dirname "$0")"
PY=/Users/esben/work/oracle-1130-cut-robust-attacker/kran-research/projects/probe-switch-cut-robust/.venv/bin/python
TAG=$1; MODE=$2; KD=$3; AD=$4; shift 4
SCRIPT=${VERA_SCRIPT:-vera_audit.py}
for r in "$@"; do
  env VERA_DEV=mps $MODE /usr/bin/time -l $PY $SCRIPT "$KD/$r.json" "$AD/${r}_adapter.pt" "out/${TAG}_$r.json" > "out/${TAG}_$r.log" 2>&1
done
date > "out/${TAG}.done"
