#!/bin/bash
# Own attack on unkeyed controls (target I, reference = my own Haar(999)), N = 200d.
cd "$(dirname "$0")"
PY=../env/.venv/bin/python; H=2442150
for run in "$@"; do
  d=$(echo $run | sed -E 's/.*_d([0-9]+)_.*/\1/'); N=$((200*d)); S=500; [ $d = 64 ] && S=1000; lr=0.03; [ $d = 512 ] && lr=0.01
  $PY vera_attack.py --run $run --pool ../data/val.bin --heldout ../data/val.bin --heldout_start $H --heldout_windows 2048 --threads 3 --N $N --steps $S --lr $lr --restarts 2 --qref 999 --seed 7 --out out/${run}_N$N.json 2>&1 | grep -v Warn
done
