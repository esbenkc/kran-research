#!/bin/bash
# Own attack at N = 200d = 51,200 on keyed d256 (lr 0.03, S 500 per build's calib selection), 2 attack seeds, 2 restarts.
cd "$(dirname "$0")"
PY=../env/.venv/bin/python; H=2442150
C="--pool ../data/val.bin --heldout ../data/val.bin --heldout_start $H --heldout_windows 2048 --threads 3 --N 51200 --steps 500 --lr 0.03 --restarts 2"
for s in 1 2 3; do for sd in 7 8; do $PY vera_attack.py --run keyed_d256_s$s $C --seed $sd --out out/k256s${s}_seed${sd}_N51200.json 2>&1 | grep -v Warn; done; done
