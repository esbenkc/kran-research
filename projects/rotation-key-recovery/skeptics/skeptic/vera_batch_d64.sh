#!/bin/bash
# Own attack on keyed d64: direct read at N = 200d = 12,800 (where build's log2 interpolation decides), plus the bracket points.
cd "$(dirname "$0")"
PY=../env/.venv/bin/python; H=2442150
C="--pool ../data/val.bin --heldout ../data/val.bin --heldout_start $H --heldout_windows 2048 --threads 2 --steps 1000 --lr 0.03 --restarts 4"
for s in 1 2 3; do
  [ -d ../models/keyed_d64_s$s ] || continue
  for sd in 7 8; do $PY vera_attack.py --run keyed_d64_s$s $C --N 12800 --seed $sd --out out/k64s${s}_seed${sd}_N12800.json 2>&1 | grep -v Warn; done
done
for N in 8192 10240 16384; do $PY vera_attack.py --run keyed_d64_s1 $C --N $N --seed 7 --out out/k64s1_seed7_N$N.json 2>&1 | grep -v Warn; done
