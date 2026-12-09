#!/bin/bash
# list-free-trigger 8B job (PREREG): ONE cp.py process, 3 fresh real-cue (REPLAY) seeds + 2 fresh coin-flip (CF) controls.
# Snapshots of the read modules every 128 updates from 0; a switched run leaves at the first dev check >= T + 256;
# cap 4,096; wall-stop 05:15 CET (04:15 UTC). Resume state every 256 updates (rerun this script to continue).
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 SC_ROOT=$PWD PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
RUNS="REPLAY:5:4096 REPLAY:6:4096 REPLAY:7:4096 CF:8:4096 CF:9:4096"
exec ../.venv/bin/python cp.py --runs $RUNS --snap-every 128 --leave-after 256 --wall-stop 2026-12-09T04:15 \
  --chunk-runs 5 --resume "$@"
