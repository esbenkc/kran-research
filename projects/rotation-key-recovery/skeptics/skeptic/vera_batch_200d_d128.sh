#!/bin/bash
# Own attack at exactly N = 200d on each keyed d128 seed, two attack seeds: g >= 0.9 <=> that cell is under the bar.
cd "$(dirname "$0")"
PY=../env/.venv/bin/python; H=2442150
C="--pool ../data/val.bin --heldout ../data/val.bin --heldout_start $H --heldout_windows 2048 --threads 2 --N 25600 --steps 500 --lr 0.03 --restarts 4"
$PY vera_attack.py --run keyed_d128_s1 $C --seed 7 --out out/k128s1_seed7_N25600.json 2>&1 | grep -v Warn
for s in 2 3; do for sd in 7 8; do
  $PY vera_attack.py --run keyed_d128_s$s $C --seed $sd --out out/k128s${s}_seed${sd}_N25600.json 2>&1 | grep -v Warn
done; done
