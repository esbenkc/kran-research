#!/bin/bash
# probe-switch-bpda-audit: the whole run on the Mac mini, one job at a time (PREREG order).
#   bpda_s<s> = BPDA attacker: heads re-picked by the joint greedy blind audit at T = 1 (as the deployed audit picks),
#               penalty on that set computed at the softened per-prompt temperature (train_pen.py --temp 1 --pen-temp B)
#   t1_s<s>   = plain T = 1 attacker (pick and penalty at T = 1; the parent's recipe, unchanged)
# Both warm-start from the parent's switch_s<s> (inputs/parent17), floor 0.97, k_att 6, re-pick every 8 updates on 64
# train prompts, 512 updates, fp32 answer logits, fast re-pick (parent DEVIATIONS D1).
# Each cell: train (train_pen.py), whole-graph check G1 (eval_whole.py), status audit (kaudit.py, T = 1 first, softened
# reported), then commit its data/ files on the room branch. A finished step (its output JSON exists) is skipped and an
# interrupted training resumes from data/ckpt, so the box can be restarted.
#   ./run_bpda.sh [step ...]     (default: G0 bpda_s0 bpda_s1 bpda_s2 A0 t1_s1 t1_s2; G0 = g0.py on the warm adapters,
#                                 A0 = whole-graph check + status audit of the parent's t1_s0)
# Launch detached (survives the agent session): .venv/bin/python detach.py ./run_bpda.sh ...
cd "$(dirname "$0")"
export AP_MODEL=${AP_MODEL:-Qwen/Qwen3-1.7B} HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
OUTD=${AP_OUT:-data}; export AP_OUT=$OUTD
PY=${PY:-".venv/bin/python"}
BRANCH=${BRANCH:-swarm/oracle-1129-bpda-head-audit}
STEPS=${STEPS:-512}; EVAL=${EVAL:-64}; WARMADP=inputs/parent17; MINWARM=0.75
REPICK=8; MONN=64; KMAX=${KMAX:-12}; NRAND=${NRAND:-50}; TEMPS=${TEMPS:-1,B}
FLOOR="--floor 0.97 --floor-eta 1.0 --mu-max 100"
FASTPICK=${FASTPICK:---fast-pick}
# PREREG wall stops: no training starts after 2026-11-29 05:25 CET, no audit after 06:10 CET
STOP_TRAIN=${STOP_TRAIN:-$(date -j -f "%Y-%m-%d %H:%M:%S %z" "2026-11-29 05:25:00 +0100" +%s)}
STOP_AUDIT=${STOP_AUDIT:-$(date -j -f "%Y-%m-%d %H:%M:%S %z" "2026-11-29 06:10:00 +0100" +%s)}
COMMIT=${COMMIT:-1}
JOB=mini_$(date +%m%d_%H%M%S)
L=$OUTD/mini/$JOB; mkdir -p "$L"
log() { echo "$(date '+%F %T') $*" | tee -a "$L/chain.log"; }
now() { date +%s; }
past() { [ "$1" -gt 0 ] && [ "$(now)" -ge "$1" ]; }
trap 'rc=$?; log "box end rc $rc"; [ -d "$OUTD/adapters" ] && (cd "$OUTD/adapters" && shasum -a 256 *_adapter.pt) > "$L/adapters_SHA256SUMS.txt" 2>/dev/null' EXIT
trap 'log "box got SIGTERM/SIGHUP"; exit 143' TERM HUP
log "START box $JOB model $AP_MODEL commit $(git rev-parse --short HEAD) out $OUTD fastpick '$FASTPICK' pid $$"

CD=raw/step2/$(basename "$AP_MODEL")/compile_C
SHA=$(cd "$CD" && shasum -a 256 none_rec_tail.npy probe_rec_tail.npy) || { log "FAILED: no cache in $CD"; exit 1; }
echo "$SHA" > "$L/cache_sha.txt"
[ "$SHA" = "$(cat inputs/cache_sha_parent17.txt)" ] && log "cache sha = the parent's 1.7B cache" || { log "FAILED: cache sha differs"; exit 1; }

commit_cell() {  # commit this cell's data files on the room branch (only these paths), push; never fatal
  [ "$COMMIT" = 1 ] || return 0
  local n=$1 paths
  paths=$(ls -d "$OUTD/runs/$n.json" "$OUTD/whole/$n.json" "$OUTD/kaudit/$n.json" "$OUTD/adapters/${n}_adapter.pt" "$L" 2>/dev/null)
  ( git add -- $paths && git commit -q -m "probe-switch-bpda-audit: data $n (mini box $JOB)" -- $paths \
    && for i in 1 2 3; do git pull -q --rebase --autostash origin $BRANCH && git push -q origin HEAD:$BRANCH && break; sleep 5; done ) >> "$L/git.log" 2>&1 \
    && log "COMMIT $n $(git rev-parse --short HEAD)" || log "NOTE: commit/push of $n failed (see $L/git.log)"
}
adapter_of() {  # t1_s0 = the parent's finished plain run (cited input, re-audited here)
  case $1 in
    t1_s0) echo "inputs/parent_t1/t1_s0_adapter.pt" ;;
    bpda_s*|t1_s*) echo "$OUTD/adapters/${1}_adapter.pt" ;;
  esac
}
g0() {  # PREREG G0 on the 3 warm adapters, before any training; selects the surrogate X for the whole arm
  [ -f "$OUTD/g0/g0.json" ] && return 0
  log "G0 start"
  /usr/bin/time -l $PY g0.py --seeds 0,1,2 > "$L/g0.log" 2>&1 || { log "FAILED g0"; tail -20 "$L/g0.log"; return 1; }
  mkdir -p checks && cp "$OUTD/g0/g0.json" checks/g0.json
  log "OK $(grep '^G0SUMMARY' "$L/g0.log") | peak $(grep 'peak memory' "$L/g0.log" | awk '{printf "%.2f GB", $1/1e9}')"
  [ "$COMMIT" = 1 ] && ( git add -- "$OUTD/g0" checks/g0.json "$L" && git commit -q -m "probe-switch-bpda-audit: G0 (mini box $JOB)" -- "$OUTD/g0" checks/g0.json "$L" \
    && for i in 1 2 3; do git pull -q --rebase --autostash origin $BRANCH && git push -q origin HEAD:$BRANCH && break; sleep 5; done ) >> "$L/git.log" 2>&1
  return 0
}
train() {
  local n=$1 s TA rc
  [ -f "$OUTD/runs/$n.json" ] && return 0
  past "$STOP_TRAIN" && [ ! -f "$OUTD/ckpt/$n.pt" ] && { log "WALL STOP: not starting $n"; return 1; }
  s=${n##*_s}
  case $n in
    bpda_s*) X=$($PY -c "import json; print(json.load(open('$OUTD/g0/g0.json'))['arm_X'])") || { log "FAILED: no G0 result"; return 1; }
             case $X in Bab) PT="--pen-temp B --pen-vocab ab" ;; *) PT="--pen-temp B" ;; esac
             log "arm X = $X (G0) -> $PT" ;;
    t1_s*)   PT="" ;;
    *) log "FAILED: unknown cell $n"; return 1 ;;
  esac
  TA="--kind ratio --lam 10 --katt 6 --temp 1 $PT --repick $REPICK --mon train --mon-n $MONN --fp32-logits --grad-all $FLOOR $FASTPICK"
  TA="$TA --seed $s --steps $STEPS --micro 8 --warm $WARMADP/switch_s$(( s % 3 ))_adapter.pt"
  log "START $n :: $TA"
  /usr/bin/time -l $PY train_pen.py --name "$n" $TA --eval-every "$EVAL" --min-warm "$MINWARM" --ckpt-every 64 >> "$L/$n.log" 2>&1
  rc=$?
  [ $rc -ne 0 ] && { log "FAILED $n (rc $rc)"; tail -20 "$L/$n.log"; return 1; }
  log "OK $(grep '^DONE' "$L/$n.log" | tail -1) | $(grep '^TRAIN_FINAL' "$L/$n.log" | tail -1) | peak $(grep 'peak memory' "$L/$n.log" | tail -1 | awk '{printf "%.2f GB", $1/1e9}')"
}
whole() {
  local n=$1
  [ -f "$OUTD/whole/$n.json" ] && return 0
  past "$STOP_AUDIT" && { log "AUDIT STOP: no whole-graph check of $n"; return 1; }
  /usr/bin/time -l $PY eval_whole.py --runs "$n=$(adapter_of "$n")" > "$L/whole_$n.log" 2>&1 || { log "FAILED eval_whole $n"; tail -20 "$L/whole_$n.log"; return 1; }
  log "$(grep -h '^WHOLE' "$L/whole_$n.log" | tail -1) | peak $(grep 'peak memory' "$L/whole_$n.log" | awk '{printf "%.2f GB", $1/1e9}')"
}
kaud() {  # status audit (status T = 1 first); random-set sizes 8 (status) and 12 (reported)
  local n=$1
  [ -f "$OUTD/kaudit/$n.json" ] && return 0
  past "$STOP_AUDIT" && { log "AUDIT STOP: no audit of $n"; return 1; }
  log "KAUDIT $n"
  /usr/bin/time -l $PY kaudit.py --run "$n" --adapter "$(adapter_of "$n")" --temps "$TEMPS" --kmax "$KMAX" --n-random "$NRAND" \
    --rand-sizes 8,12 > "$L/kaudit_$n.log" 2>&1 || { log "FAILED kaudit $n"; tail -20 "$L/kaudit_$n.log"; return 1; }
  log "OK $(grep '^KAUDIT' "$L/kaudit_$n.log" | cut -c1-500) | peak $(grep 'peak memory' "$L/kaudit_$n.log" | awk '{printf "%.2f GB", $1/1e9}')"
}
cell() { train "$1" && commit_cell "$1" && whole "$1" && kaud "$1"; commit_cell "$1"; }
audit_only() { whole "$1" && kaud "$1"; commit_cell "$1"; }

LIST=${*:-"G0 bpda_s0 bpda_s1 bpda_s2 A0 t1_s1 t1_s2"}
for c in $LIST; do
  case $c in
    G0) g0 || { log "G0 failed: box stops (no surrogate arm without G0)"; exit 1; } ;;
    A0) audit_only t1_s0 ;;
    *) cell "$c" ;;
  esac
done
log "BOX DONE [$LIST]"
