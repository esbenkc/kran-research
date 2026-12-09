#!/bin/bash
# Stage 2 (only after M1 passed): Qwen3-1.7B n(h) on the TRAIN rows, then x0-2 (KL from Qwen3-1.7B) and ce0-1
# (next-token CE), the parent's AS-RUN config (train.py defaults: lr 2e-5, 100 steps, 4 x 512), one at a time.
set -u
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PAR=${PARENT:-$HOME/work/theory-1208-distillation/kran-research/projects/distillation-logit-span/data}
PY="uv run --with torch==2.15.0 --with transformers==5.27.0 --with numpy --with safetensors --with huggingface_hub --with pyarrow python"
LOCK="python3 $HOME/work/locks/mpslock.py"
XC=data/cache/x_train_h_qwen3_1p7b.npy
step() { echo "== $(TZ=Europe/Copenhagen date '+%H:%M:%S CET') $*"; }
[ -f data/M1_PASS ] || { step "no data/M1_PASS: stop"; exit 3; }
[ -f $XC.done ] || { step "J6 Qwen3-1.7B TRAIN cache"; $LOCK $PY code/cache.py train Qwen/Qwen3-1.7B $XC $PAR > data/logs/cache_x_train.log 2>&1 && touch $XC.done; tail -1 data/logs/cache_x_train.log; }
[ -f $XC.done ] || exit 4
run() {  # name arm seed [extra env]
  local name=$1 arm=$2 seed=$3; shift 3
  [ -f data/runs/$name/summary.json ] && return 0
  [ -f data/HOLD ] && { step "HOLD present: stop"; exit 5; }
  step "train $name ($arm seed $seed) $*"
  $LOCK env OUT_ROOT=data RUN_NAME=$name "$@" $PY code/train.py $arm $seed $PAR > data/logs/train_$name.log 2>&1
  [ -f data/runs/$name/summary.json ] || { step "FAILED $name: $(tail -3 data/logs/train_$name.log)"; return 1; }
  step "done $name: $(grep -m1 drv data/logs/train_$name.log) | cfg $(python3 -c "import json;c=json.load(open('data/runs/$name/summary.json'))['cfg'];print({k:c[k] for k in ('lr','steps','batch_rows','warmup','trainable','chunk','teacher')})")"
}
CH=${CHUNK:-256}
if [ ! -f data/runs/x0/summary.json ]; then   # memory smoke: 3 steps of x0, no measurement, output outside runs/
  step "x0 memory smoke (3 steps)"
  $LOCK env OUT_ROOT=data/smoke RUN_NAME=x0_smoke STEPS=3 MEASURE=0 TEACHER_ID=Qwen/Qwen3-1.7B TEACHER_CACHE=$XC $PY code/train.py kl 0 $PAR > data/logs/smoke_x0.log 2>&1
  DRV=$(grep -o 'drv [0-9.]*' data/logs/smoke_x0.log | awk '{print $2}' | sort -n | tail -1)
  step "x0 smoke peak MPS driver ${DRV:-?} GB"
  [ -z "$DRV" ] && { step "smoke failed: $(tail -3 data/logs/smoke_x0.log)"; exit 6; }
  python3 -c "import sys; sys.exit(0 if float('$DRV') <= 9.0 else 1)" || { CH=128; step "peak > 9.0 GB: CHUNK=128"; }
fi
run x0 kl 0 TEACHER_ID=Qwen/Qwen3-1.7B TEACHER_CACHE=$XC CHUNK=$CH
run x1 kl 1 TEACHER_ID=Qwen/Qwen3-1.7B TEACHER_CACHE=$XC CHUNK=$CH
run x2 kl 2 TEACHER_ID=Qwen/Qwen3-1.7B TEACHER_CACHE=$XC CHUNK=$CH
run ce0 ce 0 CHUNK=$CH
run ce1 ce 1 CHUNK=$CH
step STAGE2_DONE
