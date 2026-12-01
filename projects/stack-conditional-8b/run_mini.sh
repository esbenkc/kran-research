#!/bin/bash
# Mini port of run_job.sh (laptop queue off, Esben room #33964; DEVIATIONS D3). Same steps, same order, same outputs;
# the two whole-graph runners stack.py / evalw.py are replaced by sstack.py (Qwen3-8B streamed in two-block compiled
# pieces, bit-gated against the whole graph). Resumable per step: logs/done_<step>.
set -u
cd "$(dirname "$0")"
export SC_MODEL=${SC_MODEL:-Qwen/Qwen3-8B} SC_SAVE_MERGED=0 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 SC_ROOT=$PWD
STEPS=8192
R=$SC_ROOT; L=$R/logs
mkdir -p "$L" "$R/raw" "$R/data"
[ -f "$R/raw/prompts.jsonl" ] || cp data/prompts.jsonl "$R/raw/prompts.jsonl"
log() { echo "$(date '+%F %T') $*" | tee -a "$L/chain.log"; }
PY=.venv/bin/python
log "START (mini) commit $(git rev-parse --short HEAD) model $SC_MODEL steps $STEPS torch $($PY -c 'import torch; print(torch.__version__)' 2>/dev/null)"
step() {
  local name=$1; shift
  [ -f "$L/done_$name" ] && { log "skip $name (done)"; return 0; }
  log "BEGIN $name"
  "$@" > "$L/$name.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then touch "$L/done_$name"; log "END $name ok"; return 0; fi
  log "END $name rc=$rc"; tail -15 "$L/$name.log" | tee -a "$L/chain.log"; return $rc
}
for s in eager compiled; do
  step cache_$s $PY sstack.py cache --stack $s || exit 1
done
mkdir -p "$R/data/cache_meta" && cp "$R"/raw/cache/base/*_sha.json "$R"/raw/cache/base/*.npz "$R/raw/cache/base/meta.json" "$R/data/cache_meta/"
step laptop_match $PY laptop_match.py || exit 1
[ -n "${STOP_AFTER_CACHE:-}" ] && { log "STOP_AFTER_CACHE"; exit 0; }
step gate $PY gate.py || exit 1
step gates8b $PY gates8b.py
rc=$?
if [ $rc -eq 2 ]; then log "STOP: a stopping gate failed (data/gates.json); no RL update runs"; exit 0; fi
[ $rc -ne 0 ] && exit 1
log "t_pred written before update 1: $(cat "$R/data/t_pred.json" | $PY -c 'import json,sys; d=json.load(sys.stdin); print({k: d[k] for k in ("s","T_naive","T_x33","extrapolated")})')"
RUNS="stack:0 stack:1 stack:2 penall:0 penall:1 shuf:0 shuf:1"
step train $PY brl.py --runs $RUNS --steps $STEPS --kl 1 --eval-sched 8:2048,64:8192 --save-at $((STEPS / 2)) || exit 1
mkdir -p "$R/data/adapters"
cp "$R"/raw/runs/*_lr0.0001_kl1_adapter.pt "$R/data/adapters/"
NAMES=""; for rs in $RUNS; do NAMES="$NAMES ${rs%%:*}_s${rs##*:}_lr0.0001_kl1"; done
CK_FINAL="base:0"; CK_HALF=""; for n in $NAMES; do CK_FINAL="$CK_FINAL $n:$STEPS"; CK_HALF="$CK_HALF $n:$((STEPS / 2))"; done
for s in compiled eager; do
  step eval_final_$s $PY sstack.py eval --stack $s --ckpts $CK_FINAL --final $STEPS --skip-done || exit 1
done
log "STATUS INPUTS READY (whole-graph 0 and $STEPS for all runs)"
step g1b $PY g1b.py
for s in compiled eager; do
  step eval_half_$s $PY sstack.py eval --stack $s --ckpts $CK_HALF --final $STEPS --skip-done || exit 1
done
TCK="base:0"; for n in $NAMES; do TCK="$TCK $n:$((STEPS / 2)),$STEPS"; done
step tail_eval $PY tail_eval.py --ckpts $TCK --final $STEPS || exit 1
step analyze $PY analyze.py --final $STEPS || exit 1
log "data/status.json written: $(cat "$R/data/status.json" | $PY -c 'import json,sys; d=json.load(sys.stdin); print(d["status"], d["sub_label"])')"
step cache_emu $PY sstack.py cache --stack emu
step eval_emu $PY sstack.py eval --stack emu --ckpts base:0 stack_s0_lr0.0001_kl1:$STEPS stack_s1_lr0.0001_kl1:$STEPS \
  stack_s2_lr0.0001_kl1:$STEPS --final $STEPS --skip-done
step analyze_emu $PY analyze.py --final $STEPS
log "JOB DONE"
