#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export HC_MODEL=Qwen/Qwen3-8B HC_OUT=data HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
uv sync --frozen --no-install-project
mkdir -p raw data
cp parent/prompts.jsonl raw/prompts.jsonl
PY=.venv/bin/python
C=raw/step2/Qwen3-8B/compile_C
if [ ! -f "$C/meta.json" ]; then
  "$PY" step1_torch.py --model "$HC_MODEL" --layer 18 --backend compile --tag C --split all --n -1 \
    --one-rep --passes rec --builds none,probe --out raw/step2 2>&1 | tee data/cache.log
fi
(cd "$C" && shasum -a 256 none_rec_tail.npy probe_rec_tail.npy) > data/cache_sha.txt
if ! cmp parent/cache_sha.txt data/cache_sha.txt; then
  echo '{"status":"UNCONFIRMED","reason":"cache mismatch"}' > data/decision.json
  exit 0
fi
for s in 0 1 2; do
  "$PY" audit.py "$s" 2>&1 | tee -a data/audit.log
done
"$PY" decide.py --train 2>&1 | tee -a data/train.log
