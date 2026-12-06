#!/bin/bash
# J2c: the secondaries after the frozen wall-stop (DEVIATIONS D1/D5): exploratory, never in the status.
# Own output dir and checkpoint; runs to each arm's cap (no wall-stop).
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 SC_ROOT=$PWD PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
RUNS="Pv:3 Pv:4 P02:3 P02:4 Lf:3 Lf:4"
exec .venv/bin/python cp.py --runs $RUNS --chunk-runs 3 --resume --ckpt raw/ckpt/post.pt --out data/runs_post
