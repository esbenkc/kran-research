#!/bin/bash
# Rebuild the two block-34 input caches of Qwen3-8B (deleted from disk on 22-23/12) with stack-conditional-8b's
# sstack.py, unchanged (streamed two-block pieces; the mini cannot hold the whole 8B graph). Then check them bit for
# bit against the hashes of the 1/12 caches (inputs/cache_sha.json, inputs/cache_ref/). Runs AFTER the PREREG stamp.
set -u
cd "$(dirname "$0")"
export SC_MODEL=Qwen/Qwen3-8B SC_ROOT=$PWD HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
mkdir -p logs raw/cache/base
[ -f raw/prompts.jsonl ] || cp inputs/prompts.jsonl raw/prompts.jsonl
for s in eager compiled; do
  if [ ! -f raw/cache/base/${s}_rec_tail.npy ]; then
    .venv/bin/python sstack.py cache --stack $s > logs/cache_$s.log 2>&1 || { tail -5 logs/cache_$s.log; exit 1; }
  fi
  # not used by this project (pairs feed whole-graph evals; logits are 2 x 196 MB): keep the disk small
  rm -f raw/cache/base/${s}_pair_r.npy raw/cache/base/${s}_pair_d.npy raw/cache/base/${s}_plain_logits.npy \
        raw/cache/base/${s}_rec_logits.npy
  tail -1 logs/cache_$s.log
done
.venv/bin/python check_cache.py
