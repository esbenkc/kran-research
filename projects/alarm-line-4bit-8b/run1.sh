#!/bin/bash
# Run 1 (PREREG s2 order): pile windows on every build + bf16 statements only. One process at a time.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
$PY stream.py --build bf16 --set pile
$PY stream.py --build bf16 --set stmt
$PY stream.py --build kernel --set pile
for q in 4 8 3; do
  until $PY wait_files.py mlx-community/Qwen3-8B-${q}bit; do sleep 30; done
  $PY stream.py --build q$q --set pile
done
echo RUN1_DONE
