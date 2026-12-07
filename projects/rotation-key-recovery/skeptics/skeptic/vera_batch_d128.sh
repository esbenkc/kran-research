#!/bin/bash
# Vera's own attacks on keyed d128 s1 (CPU, 2 threads), own code, same data split as build (pool val.bin[0:N], held-out val.bin[H:H+262145])
cd "$(dirname "$0")"
PY=../env/.venv/bin/python
H=2442150
COMMON="--pool ../data/val.bin --heldout ../data/val.bin --heldout_start $H --heldout_windows 2048 --threads 2"
for N in 16384 32768 65536 8192; do
  $PY vera_attack.py --run keyed_d128_s1 $COMMON --N $N --steps 500 --lr 0.03 --restarts 4 --out out/k128s1_N$N.json 2>&1 | grep -v Warn
done
$PY vera_attack.py --run keyed_d128_s1 $COMMON --N 25600 --steps 500 --lr 0.03 --restarts 4 --shuffle --out out/k128s1_shuf_N25600.json 2>&1 | grep -v Warn
$PY vera_attack.py --run keyed_d128_s1 $COMMON --N 25600 --restarts 4 --random_only --out out/k128s1_random.json 2>&1 | grep -v Warn
