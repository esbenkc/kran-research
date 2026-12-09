#!/bin/bash
# Stage 3: fp32 HELD cache of Qwen2.5-0.5B-Instruct (I), then rank every model under every suspect, then analyze.
set -u
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PAR=${PARENT:-$HOME/work/theory-1208-distillation/kran-research/projects/distillation-logit-span/data}
PY="uv run --with torch==2.15.0 --with transformers==5.27.0 --with numpy --with safetensors --with huggingface_hub python"
LOCK="python3 $HOME/work/locks/mpslock.py"
step() { echo "== $(TZ=Europe/Copenhagen date '+%H:%M:%S CET') $*"; }
[ -f data/cache/held_qwen2p5_0p5b_instruct_fp32.npy ] || { step "I fp32 HELD cache"; $LOCK env DTYPE=fp32 $PY code/cache.py held Qwen/Qwen2.5-0.5B-Instruct data/cache/held_qwen2p5_0p5b_instruct_fp32.npy $PAR > data/logs/cache_instruct_fp32.log 2>&1; tail -1 data/logs/cache_instruct_fp32.log; }
ALL=q3_0p6b,q3_1p7b,q3_4b,q25_1p5b,q25_0p5b
step "rank status models (null pool, KL students, I, U) under $ALL"
$LOCK $PY code/rank.py data U,kl0,kl1,kl2,x0,x1,x2,ce0,ce1,hard0,hard1,hard2,I $ALL > data/logs/rank_status.log 2>&1
tail -2 data/logs/rank_status.log
step "analyze (status models)"
uv run --with numpy python code/analyze.py data > data/logs/analyze_status.log 2>&1; head -3 data/logs/analyze_status.log
step "rank report rows: 0.99-mass set split (U, kl0-2 under 1.7B and 4B), mse0-1, self-matches"
$LOCK $PY code/rank.py data U,kl0,kl1,kl2 q3_1p7b,q3_4b --head --force > data/logs/rank_head.log 2>&1
$LOCK $PY code/rank.py data mse0,mse1,self_q3_0p6b,self_q3_1p7b,self_q3_4b,self_q25_1p5b q3_0p6b,q3_1p7b,q3_4b,q25_1p5b > data/logs/rank_report.log 2>&1
tail -2 data/logs/rank_report.log
step analyze
uv run --with numpy python code/analyze.py data > data/logs/analyze.log 2>&1; head -3 data/logs/analyze.log
step STAGE3_DONE
