#!/bin/bash
cd "$(dirname "$0")"
PY=../env/.venv/bin/python
H=2442150
COMMON="--pool ../data/val.bin --heldout ../data/val.bin --heldout_start $H --heldout_windows 2048 --threads 2"
for N in 16384 32768; do
  $PY vera_attack.py --run keyed_d128_s1 $COMMON --N $N --steps 1000 --lr 0.03 --restarts 4 --out out/k128s1_S1000_N$N.json 2>&1 | grep -v Warn
done
$PY vera_attack.py --run keyed_d128_s1 $COMMON --N 25600 --steps 500 --lr 0.03 --restarts 4 --seed 8 --out out/k128s1_seed8_N25600.json 2>&1 | grep -v Warn
