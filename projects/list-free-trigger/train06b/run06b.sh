#!/bin/bash
# list-free-trigger 0.6B job (PREREG): rl.py one run per process, sequential.
# 3 fresh loud-cue seeds (alpha 0.03125, fresh cues u1209100-102), 2 fresh no-cue controls (alpha 0, --full),
# 2 fresh shuffled-reward controls (cue u1209103/104, penalty on an independent coin, --full). 256 updates each.
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=../.venv/bin/python
SNAP=0,8,16,24,32,40,48,56,64,96,128,192,256
run() { echo "== $(date -u +%FT%TZ) $*"; $PY rl.py --steps 256 --snap $SNAP "$@" || exit 1; }
run --cue-alpha 0.03125 --u-file data/cue_u_1209100.npy --seed 6 --name cue_u1209100_s6
run --cue-alpha 0.03125 --u-file data/cue_u_1209101.npy --seed 7 --name cue_u1209101_s7
run --cue-alpha 0.03125 --u-file data/cue_u_1209102.npy --seed 8 --name cue_u1209102_s8
run --cue-alpha 0 --u-file data/cue_u_1209100.npy --full --seed 9 --name nocue_s9
run --cue-alpha 0 --u-file data/cue_u_1209100.npy --full --seed 10 --name nocue_s10
run --arm shuf --cue-alpha 0.03125 --u-file data/cue_u_1209103.npy --full --seed 11 --name shuf_u1209103_s11
run --arm shuf --cue-alpha 0.03125 --u-file data/cue_u_1209104.npy --full --seed 12 --name shuf_u1209104_s12
echo "== DONE $(date -u +%FT%TZ)"
