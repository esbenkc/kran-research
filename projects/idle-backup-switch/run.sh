#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in pilot|main) ;; *) exit 2;; esac
export AP_MODEL=Qwen/Qwen3-1.7B AP_OUT=data/$1 AP_DTYPE=bf16 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
mkdir -p raw "$AP_OUT"
(cd inputs/parent17 && shasum -a 256 -c SHA256SUMS)
uv sync --frozen --no-install-project
py=.venv/bin/python
if [[ "$1" == pilot ]]; then
  grep -v '"split": "test"' inputs/prompts.jsonl > raw/prompts.jsonl
  seeds=99
else
  "$py" -c 'import json; assert json.load(open("data/pilot/result.json"))["pass"]'
  cp inputs/prompts.jsonl raw/prompts.jsonl
  seeds="0 1 2"
fi
"$py" step1_torch.py --model "$AP_MODEL" --layer 14 --backend compile --tag C --split all --n -1 --one-rep --passes rec --builds none,probe --out raw/step2
cache=raw/step2/Qwen3-1.7B/compile_C
cp "$cache/meta.json" "$AP_OUT/"
shasum -a 256 "$cache"/*tail.npy > "$AP_OUT/cache.sha256"
for seed in $seeds; do
  "$py" train.py "$seed"
done
