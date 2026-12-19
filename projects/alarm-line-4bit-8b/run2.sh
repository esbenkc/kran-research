#!/bin/bash
# Run 2 (PREREG s2 order: only after data/results/predictions.json is committed and pushed): statements on the other builds.
set -e
cd "$(dirname "$0")"
git ls-files --error-unmatch data/results/predictions.json >/dev/null
PY=.venv/bin/python
for b in q4 kernel q8 q3; do
  if [ "${b:0:1}" = q ]; then until $PY wait_files.py mlx-community/Qwen3-8B-${b:1}bit; do sleep 30; done; fi
  $PY stream.py --build $b --set stmt
done
echo RUN2_DONE
