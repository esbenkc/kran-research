#!/bin/bash
# usage: run.sh LOGNAME args... ; runs vera_rebuild.py under the box-wide MPS lock, logs to LOGNAME.log, then DONE marker
cd "$(dirname "$0")"
LOG="$1"; shift
PY=$HOME/work/oracle-1209-list-free-trigger/kran-research/projects/list-free-trigger/.venv/bin/python
python3 "$HOME/work/locks/mpslock.py" /usr/bin/time -l "$PY" vera_rebuild.py "$@" > "$LOG.log" 2>&1
echo "exit $?" >> "$LOG.log"
touch "$LOG.done"
echo DONE
