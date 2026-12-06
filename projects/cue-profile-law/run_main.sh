#!/bin/bash
# The one training job of cue-profile-law (PREREG section 3). All runs start together at update 0 in one process.
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 SC_ROOT=$PWD PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
RUNS="P:3 P:4 P:5 REPLAY:3 REPLAY:4 L:3:1024 L:4:1024 CF:3:4096 CF:4:4096 Pv:3 Pv:4 P02:3 P02:4 Lf:3 Lf:4 Lb:3:1024 Lb:4:1024 M:3 M:4 REPLAY:0:256"
exec .venv/bin/python cp.py --runs $RUNS --wall-stop 2026-12-06T18:15 --chunk-runs 4
