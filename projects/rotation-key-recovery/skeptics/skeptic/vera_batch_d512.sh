#!/bin/bash
# Own attack at N = 200d = 102,400 on keyed d512 (CPU). 1 restart: the LayerNorm mirror makes R and HR equivalent, so the det search is moot.
cd "$(dirname "$0")"
PY=../env/.venv/bin/python; H=2442150
C="--pool ../data/val.bin --heldout ../data/val.bin --heldout_start $H --heldout_windows 1024 --threads 3 --N 102400 --steps 500 --lr 0.01 --restarts 1"
for s in 1 2 3; do $PY vera_attack.py --run keyed_d512_s$s $C --seed 7 --out out/k512s${s}_seed7_N102400.json 2>&1 | grep -v Warn; done
