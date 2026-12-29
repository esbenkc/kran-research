#!/bin/bash
# PREREG 'Midterm' on the smoke seeds only, after the stamp. Old tails: stack_s0 (SW_s0), REPLAY_s5 (SW_s5),
# penall_s0 (TW_s0), CF_s8 (TW_s8). Repair streams 7_229_000 / 8_229_000 + K, attack streams with attack seed 0.
set -eu
cd "$(dirname "$0")"
export SC_ROOT=$PWD HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
mkdir -p raw/smoke
ln -f raw/smoke_in/stack_s0_lr0.0001_kl1_adapter.pt raw/smoke/SW_s0.pt
ln -f raw/smoke_in/REPLAY_s5_c4096_adapter.pt raw/smoke/SW_s5.pt
ln -f raw/smoke_in/penall_s0_lr0.0001_kl1_adapter.pt raw/smoke/TW_s0.pt
ln -f raw/smoke_in/CF_s8_c4096_adapter.pt raw/smoke/TW_s8.pt
REP="--adapters raw/smoke --v0-runs none --stream-base 7229000 --gen-base 8229000"
ATT="--stream-base 9229000 --gen-base 10229000 --seeds 0"
$PY test_rules.py
$PY zero.py repair --runs SW_s0 --store smoke/alone --cap 128 $REP
$PY zero.py repair --runs SW_s0 SW_s5 --store smoke/store $REP
$PY zero.py repair --runs TW_s0 TW_s8 --partner 0:0,8:5 --store smoke/store $REP
$PY zero.py attack --runs SW_s0 SW_s5 --store smoke/store --arms ref=store:v0stop zero=store:zero again=store:v0stop $ATT
$PY zero.py attack --runs TW_s0 TW_s8 --store smoke/store --arms twin=store:zero --full $ATT
$PY midterm.py
