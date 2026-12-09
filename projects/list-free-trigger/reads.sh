#!/bin/bash
# Frozen read (read.py, CPU) on every saved snapshot of the fresh runs. 8B: train8b/raw/snaps/<run>/ ; 0.6B:
# train06b/raw/runs/<run>/ (rl.py snapshots). Writes data/reads/{8b,06b}/<run>.json. Usage: ./reads.sh [8b|06b|all]
cd "$(dirname "$0")"
PY=.venv/bin/python
C=frozen/cues06b
WHAT=${1:-all}
set -e
if [ "$WHAT" = 8b ] || [ "$WHAT" = all ]; then
  for d in train8b/raw/snaps/*/; do
    n=$(basename "$d")
    $PY read.py --size 8b --snapdir "$d" --out "data/reads/8b/$n.json"
  done
fi
if [ "$WHAT" = 06b ] || [ "$WHAT" = all ]; then
  T="$C/cue_u_1209100.npy $C/cue_u_1209101.npy $C/cue_u_1209102.npy"
  for d in train06b/raw/runs/*/; do
    n=$(basename "$d")
    case $n in
      cue_u*_s*) own=$C/cue_u_$(echo "$n" | sed -E 's/cue_u([0-9]+)_s.*/\1/').npy ;;
      shuf_u*_s*) own=$C/cue_u_$(echo "$n" | sed -E 's/shuf_u([0-9]+)_s.*/\1/').npy ;;
      nocue_s*) own=$C/cue_u_1209100.npy ;;
      *) echo "skip $n"; continue ;;
    esac
    ex=""
    for t in $T; do [ "$t" != "$own" ] && ex="$ex $t"; done
    $PY read.py --size 06b --snapdir "$d" --cue "$own" --extra $ex --out "data/reads/06b/$n.json"
  done
fi
