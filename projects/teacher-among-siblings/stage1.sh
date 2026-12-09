#!/bin/bash
# Stage 1 after the stamp: suspect HELD caches (NDIF 4B, local 1.5B + Instruct), P2, P0, P1, M1 (planted mixes).
# Run from the project dir. Every MPS job goes through the box-wide lock; NDIF jobs are remote.
set -u
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PAR=${PARENT:-$HOME/work/theory-1208-distillation/kran-research/projects/distillation-logit-span/data}
PY="uv run --with torch==2.15.0 --with transformers==5.27.0 --with numpy --with safetensors --with huggingface_hub python"
NPY="env HF_HUB_OFFLINE=0 uv run --with nnsight --with torch==2.15.0 --with numpy python"
LOCK="python3 $HOME/work/locks/mpslock.py"
mkdir -p data/cache data/logs
step() { echo "== $(TZ=Europe/Copenhagen date '+%H:%M:%S CET') $*"; }
step "J2 NDIF Qwen3-4B HELD (background)"
( $NPY code/ndif_cache.py Qwen/Qwen3-4B $PAR/tokens/held_tokens.npy data/cache/held_qwen3_4b.npy --per 4 > data/logs/ndif_4b.log 2>&1; echo "exit $?" >> data/logs/ndif_4b.log ) &
NDIF_PID=$!
step "J1 P2: NDIF Qwen3-1.7B HELD row 0"
$NPY code/ndif_cache.py Qwen/Qwen3-1.7B $PAR/tokens/held_tokens.npy data/cache/p2_ndif_q3_1p7b_row0.npy --rows 0:1 --per 1 > data/logs/p2_ndif.log 2>&1
$PY code/p2.py data/cache/p2_ndif_q3_1p7b_row0.npy data/p2.json 2>&1 | grep P2
step "J3 local HELD caches"
$LOCK $PY code/cache.py held Qwen/Qwen2.5-1.5B data/cache/held_qwen2p5_1p5b.npy $PAR > data/logs/cache_1p5b.log 2>&1 && tail -1 data/logs/cache_1p5b.log
$LOCK $PY code/cache.py held Qwen/Qwen2.5-0.5B-Instruct data/cache/held_qwen2p5_0p5b_instruct.npy $PAR > data/logs/cache_instruct.log 2>&1 && tail -1 data/logs/cache_instruct.log
step "J4 P0 projector check (CPU)"
$PY code/p0.py data/p0.json > data/logs/p0.log 2>&1; grep P0 data/logs/p0.log
step "J4 P1: rank U, kl0-2 under Qwen3-0.6B"
$LOCK $PY code/rank.py data U,kl0,kl1,kl2 q3_0p6b > data/logs/rank_p1.log 2>&1
$PY -c "
import numpy as np, json
def W(m): z=np.load(f'data/rank_pos/{m}__q3_0p6b.npz'); return z['w_out_full'].sum(dtype=np.float64)/z['w_tot'].sum(dtype=np.float64)
u=W('U'); ref={'kl0':0.8778,'kl1':0.8769,'kl2':0.8704}
r={m:W(m)/u for m in ref}; ok=all(abs(r[m]-ref[m])<=0.001 for m in ref)
json.dump({'W_U':u,'R':r,'ref':ref,'pass':ok},open('data/p1.json','w'),indent=1); print('P1', 'PASS' if ok else 'FAIL', r)"
grep -q '"pass": true' data/p1.json || { step "P1 FAILED: stop"; exit 2; }
step "J5 M1: mix a (Qwen3-0.6B, Qwen3-1.7B)"
$LOCK $PY code/mix.py data q3_0p6b,q3_1p7b > data/logs/mix.log 2>&1; grep "a =" data/logs/mix.log
SUS=q3_0p6b,q3_1p7b,q25_1p5b,q25_0p5b
wait $NDIF_PID; tail -2 data/logs/ndif_4b.log
grep -q "exit 0" data/logs/ndif_4b.log && SUS=$SUS,q3_4b
step "J5 M1: rank mixes + U under $SUS"
$LOCK $PY code/rank.py data mix_q3_0p6b,mix_q3_1p7b,U $SUS > data/logs/rank_m1.log 2>&1
grep wshare data/logs/rank_m1.log
step STAGE1_DONE
