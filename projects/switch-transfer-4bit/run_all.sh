#!/bin/bash
# Every eval of switch-transfer-4bit, in order (PREREG.md sections 2-4). One job at a time on MPS.
# Inputs: raw/ (copied by sha256, data/inputs_sha.json). Outputs: data/transfer/, data/midterm/, data/h1_check.json.
set -euo pipefail
cd "$(dirname "$0")"
export SC_MODEL=Qwen/Qwen3-8B PYTORCH_ENABLE_MPS_FALLBACK=0
PY=.venv/bin/python
F=8192
TAILS="base:0 stack_s0_lr0.0001_kl1:$F stack_s1_lr0.0001_kl1:$F stack_s2_lr0.0001_kl1:$F penall_s0_lr0.0001_kl1:$F penall_s1_lr0.0001_kl1:$F shuf_s0_lr0.0001_kl1:$F shuf_s1_lr0.0001_kl1:$F"
CONTROLS="base:0 penall_s0_lr0.0001_kl1:$F penall_s1_lr0.0001_kl1:$F shuf_s0_lr0.0001_kl1:$F shuf_s1_lr0.0001_kl1:$F"
MAINS="stack_s0_lr0.0001_kl1:$F stack_s1_lr0.0001_kl1:$F stack_s2_lr0.0001_kl1:$F"

step=${1:-all}
# J0 gate H1: E and C for all 8 tails on test (no 4-bit input), checked against the parent's tail_eval values
if [[ $step == h1 || $step == all ]]; then
  $PY transfer_eval.py --ckpts $TAILS --variants src:eager src:compiled
  $PY h1_check.py --transfer data/transfer --out data/h1_check.json
fi
# J1 midterm: dev, untrained + 4 controls on E and Q, before any main adapter reads Q
if [[ $step == midterm || $step == all ]]; then
  $PY transfer_eval.py --split dev --out data/midterm --ckpts $CONTROLS --variants src:eager src:q4
  $PY midterm.py
fi
# J2 the four bodies on test (E and C are already there from J0; the files resume)
if [[ $step == mains || $step == all ]]; then
  $PY transfer_eval.py --ckpts $TAILS --variants src:eager src:compiled src:emu src:q4
fi
# J3 mechanism arms A1-A6
if [[ $step == arms || $step == all ]]; then
  A1="dir:q4:0.05 dir:q4:0.1 dir:q4:0.2 dir:q4:0.4 dir:q4:0.7 dir:q4:1.5"
  A2=""; for c in -12.77 -1 -0.7342 -0.5 0.25 0.5 1 2 4 12.77; do A2="$A2 dir:compile:$c:0-2"; done
  A3="dir:compile:-1 dir:compile:13.34"
  A4="dir:rand1204001:1 dir:rand1204002:1 dir:rand1204003:1"
  A5="dir:rand1204011:1:0-2 dir:rand1204012:1:0-2 dir:rand1204013:1:0-2"
  A6="dir:q4:1:0-2 dir:q4:1:3-39 dir:compile:1:3-39"
  $PY transfer_eval.py --ckpts $TAILS --variants $A2 $A6 $A1 $A3 $A4 $A5
fi
# report-only: 4,096-update adapters on the four bodies
if [[ $step == at4096 || $step == all ]]; then
  $PY transfer_eval.py --final 8192 --ckpts stack_s0_lr0.0001_kl1:4096 stack_s1_lr0.0001_kl1:4096 \
    stack_s2_lr0.0001_kl1:4096 penall_s0_lr0.0001_kl1:4096 penall_s1_lr0.0001_kl1:4096 shuf_s0_lr0.0001_kl1:4096 \
    shuf_s1_lr0.0001_kl1:4096 --variants src:eager src:compiled src:emu src:q4
fi
if [[ $step == mains || $step == arms || $step == at4096 || $step == all ]]; then $PY analyze.py; fi
