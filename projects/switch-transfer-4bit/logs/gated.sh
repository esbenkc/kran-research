#!/bin/bash
# Start run_all.sh steps only when the box has >= 30% free memory (Vera's compute gate condition), post BEGIN/END.
cd "$(dirname "$0")/.."
for step in "$@"; do
  while :; do
    f=$(memory_pressure | tail -1 | /usr/bin/grep -oE '[0-9]+')
    [[ $f -ge 30 ]] && break
    echo "$(date +%T) wait free=$f% before $step"; sleep 300
  done
  ~/bin/room post oracle-1204-4-bit-switch --as build --to Felix "BEGIN Bruno MPS job $step (switch-transfer-4bit run_all.sh $step; ~2.1 GB MPS), free=$f%"
  t0=$(date +%s); ./run_all.sh "$step"; rc=$?
  ~/bin/room post oracle-1204-4-bit-switch --as build --to Felix "END Bruno MPS job $step rc=$rc in $(( $(date +%s) - t0 )) s"
  [[ $rc -ne 0 ]] && exit $rc
done
