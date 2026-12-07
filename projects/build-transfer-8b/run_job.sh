#!/bin/bash
# Laptop-queue fallback for build-transfer-8b (only if the mini run cannot finish in the room). Runs in the project dir
# of a clean clone: uv sync, rebuild the parent's block-34 caches with sstack.py (Qwen3-8B streamed, the parent's mini
# cache builder; the parent's sha256 per row are in data/cache_meta for comparison), then the replay (run_mini.sh).
# Resumable: cache steps are skipped when their files exist; the replay resumes from raw/state.pt.
set -eu
cd "$(dirname "$0")"
export SC_MODEL=Qwen/Qwen3-8B SC_ROOT=$PWD HF_HUB_OFFLINE=0 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
mkdir -p logs raw/cache/base
[ -f raw/prompts.jsonl ] || cp data/prompts.jsonl raw/prompts.jsonl
[ -x .venv/bin/python ] || uv sync --frozen > logs/uv_sync.log 2>&1
for s in eager compiled; do
  [ -f raw/cache/base/${s}_rec_tail.npy ] || .venv/bin/python sstack.py cache --stack $s >> logs/cache_$s.log 2>&1
done
PY=.venv/bin/python HF_HUB_OFFLINE=0 ./run_mini.sh >> logs/train.log 2>&1
