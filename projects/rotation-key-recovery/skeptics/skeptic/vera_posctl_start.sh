#!/bin/bash
# Held-out g at a positive-control START: R exp(eps A), mean rotation angle 0.5 rad, no attack (my own random A).
cd "$(dirname "$0")"
PY=../env/.venv/bin/python; H=2442150
for run in keyed_d64_s1 keyed_d256_s1 keyed_d512_s1; do
  $PY vera_attack.py --run $run --pool ../data/val.bin --heldout ../data/val.bin --heldout_start $H --heldout_windows 2048 --threads 3 --N 1024 --restarts 1 --init_true_noise 0.5 --random_only --out out/${run}_posctl_start.json 2>&1 | grep -v Warn
done
