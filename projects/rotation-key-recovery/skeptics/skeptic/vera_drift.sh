#!/bin/bash
# Is the drift away from R in the positive control an Adam artifact? keyed d128 s1, start R exp(eps A) at 0.5 rad, N = 65,536, S = 500.
cd "$(dirname "$0")"
PY=../env/.venv/bin/python; H=2442150
C="--run keyed_d128_s1 --pool ../data/val.bin --heldout ../data/val.bin --heldout_start $H --heldout_windows 2048 --threads 2 --N 65536 --steps 500 --restarts 1 --init_true_noise 0.5"
$PY vera_attack.py $C --lr 0.03 --out out/drift_adam.json 2>&1 | grep -v Warn
for lr in 1 10 100; do $PY vera_attack.py $C --sgd --lr $lr --out out/drift_sgd_lr$lr.json 2>&1 | grep -v Warn; done
$PY vera_attack.py $C --lr 0.0 --random_only --out out/drift_start.json 2>&1 | grep -v Warn
