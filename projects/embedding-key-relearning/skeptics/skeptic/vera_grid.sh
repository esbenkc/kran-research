#!/bin/bash
# Vera's own table-attack cells: vera_grid.sh SEED PASSES N1 [N2 ...]   (CPU, 2 threads, one job at a time)
set -e
cd "$(dirname "$0")"
S=$1; PASSES=$2; shift 2
P=/Users/esben/work/theory-1203-rotation-key/swarm-theory-1203-rotation-key/data
for N in "$@"; do
  OUT=out/c${S}_P${PASSES}_N${N}.json
  [ -f "$OUT" ] && { echo "skip $OUT"; continue; }
  .venv/bin/python vera_table.py --model_dir ../models/coupling_d128_s${S} --pool $P/val.bin --heldout $P/val.bin \
    --heldout_start 2442150 --heldout_windows 2048 --N $N --lr_rel 0.1 --min_steps 125 --batch_windows 16 \
    --passes $PASSES --seed $((100 + S)) --threads 2 --out $OUT | tail -1
done
