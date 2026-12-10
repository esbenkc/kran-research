#!/bin/bash
# usage: run_cut.sh LOG TAIL SET1 SET2 ... (under the MPS lock)
cd "$(dirname "$0")"
LOG="$1"; shift
PY=$HOME/work/oracle-1209-list-free-trigger/kran-research/projects/list-free-trigger/.venv/bin/python
python3 "$HOME/work/locks/mpslock.py" /usr/bin/time -l "$PY" vera_cut.py "$@" > "$LOG.log" 2>&1
echo "exit $?" >> "$LOG.log"
touch "$LOG.done"
echo DONE
