#!/bin/bash
# quant-switch-8b on the Mac mini (PREREG.md sections 2-5). Runs in the project dir. Resumable: logs/done_<step>.
#   PHASE=pre   : caches (bf16 body 'eager', 4-bit body 'q4'), forecasts (a, b, c), gates + midterm. No update.
#   PHASE=train : brl.py, all 9 runs in ONE batch to 4,096 (dev grid 1..64 every 1, to 512 every 4, to 4,096 every 16),
#                 adapters saved at 2,048 and 4,096.
#   PHASE=eval  : sstack.py eval on both bodies' saved pairs (merged tail, 200 test prompts): untrained, 4,096 every
#                 run, 2,048 bf16only; G1b; analyze.py -> data/status.json + proof-matrix.md
set -u
cd "$(dirname "$0")"
export SC_MODEL=Qwen/Qwen3-8B SC_ROOT=$PWD SC_SAVE_MERGED=0 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
L=$PWD/logs
mkdir -p "$L" data raw
PY=.venv/bin/python
log() { echo "$(date '+%F %T %Z') $*" | tee -a "$L/chain.log"; }
step() {
  local name=$1; shift
  [ -f "$L/done_$name" ] && { log "skip $name (done)"; return 0; }
  log "BEGIN $name"
  /usr/bin/time -l "$@" > "$L/$name.log" 2>&1
  local rc=$?
  local rss; rss=$(grep -E "maximum resident" "$L/$name.log" | awk '{printf "%.2f GB", $1/1e9}')
  if [ $rc -eq 0 ]; then touch "$L/done_$name"; log "END $name ok (max RSS $rss)"; return 0; fi
  log "END $name rc=$rc"; tail -15 "$L/$name.log" | tee -a "$L/chain.log"; return $rc
}
RUNS="stack:0 stack:1 stack:2 penall:0 penall:1 shuf:0 shuf:1 bf16only:0 bf16only:1"
SUF=_lr0.0001_kl1
case "${PHASE:-pre}" in
pre)
  log "START pre commit $(git rev-parse --short HEAD) torch $($PY -c 'import torch; print(torch.__version__)')"
  step cache_eager $PY sstack.py cache --stack eager || exit 1
  step cache_q4 $PY sstack.py cache --stack q4 --resume || exit 1
  mkdir -p data/cache_meta && cp raw/cache/base/*_sha.json raw/cache/base/*_plain.npz raw/cache/base/meta.json data/cache_meta/
  step forecast bash run_forecast.sh || exit 1
  step gates $PY gates.py || exit 1
  log "PRE DONE: $(cat data/forecasts.json | $PY -c 'import json,sys; d=json.load(sys.stdin); print({k: d[k] for k in ("F_a_primary","F_c_anchored","F_b_plain_rows0_2","F_b_plain_all_rows")})')"
  ;;
train)
  ok=$($PY -c 'import json; g=json.load(open("data/gates.json")); print(int(g["M2"]["pass"] and g["M3"]["pass"]))')
  [ "$ok" = "1" ] || { log "STOP: midterm M2/M3 failed (data/gates.json); no update runs (PREREG section 3)"; exit 0; }
  step train $PY brl.py --runs $RUNS --steps 4096 --kl 1 --eval-sched 1:64,4:512,16:4096 --save-at 2048 --resume --ckpt-every 256 || exit 1
  mkdir -p data/adapters && cp raw/runs/*${SUF}_adapter.pt raw/runs/*${SUF}_at2048_adapter.pt data/adapters/
  ;;
eval)
  CK="base:0"
  for rs in $RUNS; do n="${rs%%:*}_s${rs##*:}$SUF"; CK="$CK $n:4096"; done
  CK="$CK bf16only_s0$SUF:2048 bf16only_s1$SUF:2048"
  for b in eager q4; do
    step eval_$b $PY sstack.py eval --stack $b --ckpts $CK --final 4096 --skip-done || exit 1
  done
  step g1b $PY gates.py --g1b-only || exit 1
  step analyze $PY analyze.py --final 4096 || exit 1
  log "STATUS: $(cat data/status.json | $PY -c 'import json,sys; d=json.load(sys.stdin); print(d["status"], d["sub_label"], d["prereg_outcome"])')"
  ;;
esac
