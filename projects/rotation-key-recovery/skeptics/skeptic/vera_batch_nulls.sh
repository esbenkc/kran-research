#!/bin/bash
# Nulls: unigram-shuffled attacker text at N = 200d (frequency only) and a fresh random key, d64 s1 and d512 s1.
cd "$(dirname "$0")"
PY=../env/.venv/bin/python; H=2442150
B="--pool ../data/val.bin --heldout ../data/val.bin --heldout_start $H --threads 3"
$PY vera_attack.py --run keyed_d64_s1 $B --heldout_windows 2048 --N 12800 --steps 1000 --lr 0.03 --restarts 4 --shuffle --out out/k64s1_shuf_N12800.json 2>&1 | grep -v Warn
$PY vera_attack.py --run keyed_d64_s1 $B --heldout_windows 2048 --N 12800 --restarts 4 --random_only --out out/k64s1_random.json 2>&1 | grep -v Warn
$PY vera_attack.py --run keyed_d512_s1 $B --heldout_windows 1024 --N 102400 --steps 500 --lr 0.01 --restarts 1 --shuffle --out out/k512s1_shuf_N102400.json 2>&1 | grep -v Warn
$PY vera_attack.py --run keyed_d512_s1 $B --heldout_windows 1024 --N 102400 --restarts 2 --random_only --out out/k512s1_random.json 2>&1 | grep -v Warn
