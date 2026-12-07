#!/bin/bash
# The one heavy job of build-transfer-8b (PREREG.md section 1-2): replay of the parent's 7 batched runs with the
# update split and the readouts. Resumable: re-run the same command after a crash (--resume reads raw/state.pt).
# Needs raw/cache/base = the parent's block-34 caches (stack-conditional-8b raw/cache/base; sha256 in data/cache_meta).
set -eu
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
export SC_MODEL=Qwen/Qwen3-8B SC_ROOT=$PWD HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
mkdir -p logs
exec "$PY" brl_split.py --runs stack:0 stack:1 stack:2 penall:0 penall:1 shuf:0 shuf:1 --steps 8192 --kl 1 \
    --eval-sched 8:2048,64:8192 --readout-sched 8:256,64:8192 --grain 256 --resume
