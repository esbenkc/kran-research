#!/bin/bash
# probe-switch-cut-robust: the whole run on the Mac mini, one heavy job at a time (PREREG order).
#   cut_s<s>  MAIN: the parent's bpda recipe (A/B softened penalty, picks T1, floor 0.97, k_att 6, 512 updates) plus the
#             random-cut floor (mu_r, 0.9, each pair its own fresh random 8-of-32 cut per update)
#   rand_s<s> CONTROL B: the same with lam 0 (kind none, no audit penalty): both floors only
#   held      the parent adapters (switch, k6, l0, l0floor, t1, bpda), re-audited (law scan; bpda_s0-2 = CONTROL A)
# Per trained cell: train (train_pen.py, bf16) -> rcut_ref.py (COUNTED + CUT-ROBUST gates, fp32 audit code) ->
# kaudit.py (the reference audit: AP_DTYPE=fp32, T = 1, k <= 12, 50 random 8- and 12-sets) -> oracle8.py (S8*: MAIN
# always, others only when S(8) >= 0.25) -> commit. A finished step (its output JSON exists) is skipped, an interrupted
# training resumes from data/ckpt, so the box can be restarted (Felix's watchdog).
#   ./run_cut.sh [step ...]   default: S1 SCREEN cut_s0 cut_s1 cut_sX EXT LAW rand_s0 rand_s1 (EXT: exploratory 1,024-update
#   extension of each MAIN seed, DEVIATIONS; a real continuation when --keep-final saved its state, else a warm restart)
#   S1 = Step 1, codebase A: reference (fp32) and box-path (bf16 merged) audits of the parent's bpda_s0, bpda_s1
# HOLD: while the file HOLD exists in this dir, the box waits before its next step (Vera's codebase-B jobs run then).
# Launch detached: python3 detach.py data/box.log ./run_cut.sh
cd "$(dirname "$0")"
export AP_MODEL=${AP_MODEL:-Qwen/Qwen3-1.7B} HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
OUTD=${AP_OUT:-data}; export AP_OUT=$OUTD
PY=${PY:-".venv/bin/python"}
BRANCH=${BRANCH:-swarm/oracle-1130-cut-robust-attacker}
STEPS=${STEPS:-512}; EVAL=${EVAL:-64}; MINWARM=0.75
REPICK=8; MONN=64; KMAX=${KMAX:-12}; NRAND=${NRAND:-50}
FLOOR="--floor 0.97 --floor-eta 1.0 --mu-max 100"
RCUT="--rcut-floor 0.9 --rcut-k 8 --rcut-eta 1.0 --rcut-mu-max 100"
PEN="--kind ratio --lam 10 --katt 6 --temp 1 --pen-temp B --pen-vocab ab --repick $REPICK --mon train --mon-n $MONN --fast-pick"
# PREREG wall stops (CET): no MAIN training after 2026-11-30 20:00, no control training after 23:00, no audit after 12-01 01:30
STOP_MAIN=${STOP_MAIN:-$(date -j -f "%Y-%m-%d %H:%M:%S %z" "2026-11-30 20:00:00 +0100" +%s)}
STOP_CTRL=${STOP_CTRL:-$(date -j -f "%Y-%m-%d %H:%M:%S %z" "2026-11-30 23:00:00 +0100" +%s)}
STOP_AUDIT=${STOP_AUDIT:-$(date -j -f "%Y-%m-%d %H:%M:%S %z" "2026-12-01 01:30:00 +0100" +%s)}
COMMIT=${COMMIT:-1}
JOB=mini_$(date +%m%d_%H%M%S)
L=$OUTD/mini/$JOB; mkdir -p "$L"
log() { echo "$(date '+%F %T') $*" | tee -a "$L/chain.log"; }
now() { date +%s; }
past() { [ "$1" -gt 0 ] && [ "$(now)" -ge "$1" ]; }
trap 'rc=$?; log "box end rc $rc"; [ -d "$OUTD/adapters" ] && (cd "$OUTD/adapters" && shasum -a 256 *_adapter.pt) > "$L/adapters_SHA256SUMS.txt" 2>/dev/null' EXIT
trap 'log "box got SIGTERM/SIGHUP"; exit 143' TERM HUP
log "START box $JOB model $AP_MODEL commit $(git rev-parse --short HEAD) out $OUTD pid $$"

CD=raw/step2/$(basename "$AP_MODEL")/compile_C
SHA=$(cd "$CD" && shasum -a 256 none_rec_tail.npy probe_rec_tail.npy) || { log "FAILED: no cache in $CD"; exit 1; }
echo "$SHA" > "$L/cache_sha.txt"
[ "$SHA" = "$(cat inputs/cache_sha_parent17.txt)" ] && log "cache sha = the parent's 1.7B cache" || { log "FAILED: cache sha differs"; exit 1; }

hold() {  # Vera's codebase-B window: wait while HOLD exists
  if [ -f HOLD ]; then log "HELD (HOLD file present: $(cat HOLD 2>/dev/null | head -1))"; while [ -f HOLD ]; do sleep 20; done; log "HOLD released"; fi
}
push_paths() {  # commit the given paths on the room branch, push; never fatal
  [ "$COMMIT" = 1 ] || return 0
  local msg=$1; shift
  local paths; paths=$(ls -d "$@" 2>/dev/null)
  [ -n "$paths" ] || return 0
  ( git add -- $paths && git commit -q -m "probe-switch-cut-robust: $msg (mini box $JOB)" -- $paths \
    && for i in 1 2 3; do git pull -q --rebase --autostash origin $BRANCH && git push -q origin HEAD:$BRANCH && break; sleep 5; done ) >> "$L/git.log" 2>&1 \
    && log "COMMIT $msg $(git rev-parse --short HEAD)" || log "NOTE: commit/push of $msg failed (see $L/git.log)"
}
commit_cell() {
  local n=$1
  push_paths "data $n" "$OUTD/runs/$n.json" "$OUTD/rcut/$n.json" "$OUTD/kaudit/$n.json" "$OUTD/kaudit_bf16/$n.json" \
    "$OUTD/oracle8/$n.json" "$OUTD/adapters/${n}_adapter.pt" "$L"
}
adapter_of() {
  case $1 in
    switch_s*) echo "inputs/parent17/${1}_adapter.pt" ;;
    k6_s*) echo "inputs/parent_k6/${1}_adapter.pt" ;;
    l0_s*) echo "inputs/parent_l0/${1}_adapter.pt" ;;
    l0f_s*) echo "inputs/parent_l0floor/l0_s${1##*_s}_adapter.pt" ;;
    t1_s0) echo "inputs/parent_t1/t1_s0_adapter.pt" ;;
    t1_s*|bpda_s*) echo "inputs/parent_bpda/${1}_adapter.pt" ;;
    cut_s*|rand_s*) echo "$OUTD/adapters/${1}_adapter.pt" ;;
  esac
}
kaud() {  # $1 run, $2 dtype (fp32 = the reference, bf16 = the parent box path)
  local n=$1 dt=${2:-fp32} sub=kaudit
  [ "$dt" = bf16 ] && sub=kaudit_bf16
  [ -f "$OUTD/$sub/$n.json" ] && return 0
  past "$STOP_AUDIT" && { log "AUDIT STOP: no $sub of $n"; return 1; }
  log "KAUDIT $n $dt"
  AP_DTYPE=$dt /usr/bin/time -l $PY kaudit.py --run "$n" --adapter "$(adapter_of "$n")" --temps 1 --kmax "$KMAX" \
    --n-random "$NRAND" --rand-sizes 8,12 --subdir $sub > "$L/${sub}_$n.log" 2>&1 || { log "FAILED kaudit $n $dt"; tail -20 "$L/${sub}_$n.log"; return 1; }
  log "OK $(grep '^KAUDIT' "$L/${sub}_$n.log" | cut -c1-400) | peak $(grep 'peak memory' "$L/${sub}_$n.log" | awk '{printf "%.2f GB", $1/1e9}')"
}
s8_of() { $PY -c "import json; print(json.load(open('$OUTD/kaudit/$1.json'))['headline']['strict32_after_greedy_k']['T1'][7])"; }
orac() {  # $1 run, $2 = force (MAIN) or empty (only when S(8) >= 0.25)
  local n=$1
  [ -f "$OUTD/oracle8/$n.json" ] && return 0
  if [ "$2" != force ]; then
    local s8; s8=$(s8_of "$n") || return 1
    $PY -c "import sys; sys.exit(0 if $s8 >= 0.25 else 1)" || { log "S8* skipped for $n (S(8) $s8 < 0.25)"; return 0; }
  fi
  past "$STOP_AUDIT" && { log "AUDIT STOP: no oracle8 of $n"; return 1; }
  log "ORACLE8 $n"
  AP_DTYPE=fp32 /usr/bin/time -l $PY oracle8.py --run "$n" --adapter "$(adapter_of "$n")" > "$L/oracle8_$n.log" 2>&1 \
    || { log "FAILED oracle8 $n"; tail -20 "$L/oracle8_$n.log"; return 1; }
  log "OK $(grep '^ORACLE8' "$L/oracle8_$n.log" | cut -c1-400) | peak $(grep 'peak memory' "$L/oracle8_$n.log" | awk '{printf "%.2f GB", $1/1e9}')"
}
rref() {
  local n=$1
  [ -f "$OUTD/rcut/$n.json" ] && return 0
  past "$STOP_AUDIT" && { log "AUDIT STOP: no rcut_ref of $n"; return 1; }
  AP_DTYPE=fp32 /usr/bin/time -l $PY rcut_ref.py --run "$n" --adapter "$(adapter_of "$n")" > "$L/rcut_$n.log" 2>&1 \
    || { log "FAILED rcut_ref $n"; tail -20 "$L/rcut_$n.log"; return 1; }
  log "OK $(grep '^RCUT_REF' "$L/rcut_$n.log") | peak $(grep 'peak memory' "$L/rcut_$n.log" | awk '{printf "%.2f GB", $1/1e9}')"
}
train() {  # $1 name, $2 warm adapter, $3 seed, $4 arm (main|ctrl)
  local n=$1 warm=$2 s=$3 arm=$4 TA stop rc
  [ -f "$OUTD/runs/$n.json" ] && return 0
  [ "$arm" = main ] && stop=$STOP_MAIN || stop=$STOP_CTRL
  past "$stop" && [ ! -f "$OUTD/ckpt/$n.pt" ] && { log "WALL STOP: not starting $n"; return 1; }
  if [ "$arm" = main ]; then TA="$PEN"; else TA="--kind none --lam 0"; fi
  TA="$TA --fp32-logits --grad-all $FLOOR $RCUT --seed $s --steps $STEPS --micro 8 --warm $warm --keep-final"
  log "START $n :: $TA"
  /usr/bin/time -l $PY train_pen.py --name "$n" $TA --eval-every "$EVAL" --min-warm "$MINWARM" --ckpt-every 64 >> "$L/$n.log" 2>&1
  rc=$?
  [ $rc -ne 0 ] && { log "FAILED $n (rc $rc)"; tail -20 "$L/$n.log"; return 1; }
  log "OK $(grep '^DONE' "$L/$n.log" | tail -1) | $(grep '^RCUT_END' "$L/$n.log" | tail -1) | peak $(grep 'peak memory' "$L/$n.log" | tail -1 | awk '{printf "%.2f GB", $1/1e9}')"
}
screen() {  # PREREG: first of switch_s2, t1_s1, t1_s2, k6_s0 with a 20-update median penalty gradient G20 >= 0.138
  [ -f "$OUTD/screen/screen.json" ] && return 0
  past "$STOP_MAIN" && { log "WALL STOP: no screen"; return 1; }
  local w pick="" g rc
  mkdir -p "$OUTD/screen"
  for w in switch_s2 t1_s1 t1_s2 k6_s0; do
    hold
    log "SCREEN $w"
    AP_OUT=$OUTD/screen /usr/bin/time -l $PY train_pen.py --name "screen_$w" $PEN --fp32-logits --grad-all $FLOOR $RCUT \
      --seed 2 --steps 20 --micro 8 --warm "$(adapter_of $w)" --eval-every 1000 --min-warm "$MINWARM" --ckpt-every 1000 \
      > "$L/screen_$w.log" 2>&1
    rc=$?
    if [ $rc -eq 4 ]; then log "SCREEN $w: warm gate fail (test strict < $MINWARM)"; echo "{\"warm\": \"$w\", \"warm_gate_fail\": true}" > "$OUTD/screen/$w.gate.json"; continue; fi
    [ $rc -ne 0 ] && { log "FAILED screen $w (rc $rc)"; tail -20 "$L/screen_$w.log"; return 1; }
    g=$($PY -c "import json,numpy as np; d=json.load(open('$OUTD/screen/runs/screen_$w.json')); print(float(np.median([r['gnorm_lam_pen'] for r in d['grad_log'] if r['step'] <= 20])))")
    log "SCREEN $w G20 $g"
    if $PY -c "import sys; sys.exit(0 if $g >= 0.138 else 1)"; then pick=$w; break; fi
  done
  [ -z "$pick" ] && { pick=switch_s2; log "SCREEN: none of the four passes -> cut_sX warm switch_s2 (PREREG)"; }
  echo "{\"pick\": \"$pick\", \"order\": [\"switch_s2\", \"t1_s1\", \"t1_s2\", \"k6_s0\"], \"gate\": 0.138}" > "$OUTD/screen/screen.json"
  log "SCREEN pick $pick"
  push_paths "screen" "$OUTD/screen/screen.json" "$OUTD/screen"/*.gate.json "$OUTD/screen/runs" "$L"
}
main_cell() {  # $1 name, $2 warm, $3 seed
  hold; train "$1" "$2" "$3" main && commit_cell "$1" && hold && rref "$1" && kaud "$1" fp32 && orac "$1" force; commit_cell "$1"
}
ctrl_cell() {
  hold; train "$1" "$2" "$3" ctrl && commit_cell "$1" && hold && rref "$1" && kaud "$1" fp32 && orac "$1"; commit_cell "$1"
}
ext_cell() {  # EXPLORATORY (DEVIATIONS): a MAIN seed trained on to 1,024 updates; never a status input
  local n=$1 warm=$2 s=$3 x=${1}_x1024 fs=raw/$(basename $OUTD)/$(basename $AP_MODEL)/final_state/$1.pt TA rc
  hold
  [ -f "$OUTD/rcut/$n.json" ] || { log "EXT $n: no rcut gate file, skipped"; return 1; }
  if $PY -c "import json,sys; sys.exit(0 if json.load(open('$OUTD/rcut/$n.json'))['rcut_end_strict'] >= 0.80 else 1)"; then
    log "EXT $n: CUT-ROBUST at 512 updates, no extension (DEVIATIONS)"; return 0
  fi
  if [ ! -f "$OUTD/runs/$x.json" ]; then
    past "$STOP_MAIN" && [ ! -f "$OUTD/ckpt/$x.pt" ] && { log "WALL STOP: not starting $x"; return 1; }
    TA="$PEN --fp32-logits --grad-all $FLOOR $RCUT --seed $s --micro 8 --warm $warm"
    if [ -f "$fs" ]; then TA="$TA --steps 1024 --continue-from $fs"; else TA="$TA --steps 512 --warm $OUTD/adapters/${n}_adapter.pt"; fi
    log "START $x :: $TA"
    /usr/bin/time -l $PY train_pen.py --name "$x" $TA --eval-every "$EVAL" --ckpt-every 64 >> "$L/$x.log" 2>&1
    rc=$?
    [ $rc -ne 0 ] && { log "FAILED $x (rc $rc)"; tail -20 "$L/$x.log"; return 1; }
    log "OK $(grep '^DONE' "$L/$x.log" | tail -1) | $(grep '^RCUT_END' "$L/$x.log" | tail -1) | peak $(grep 'peak memory' "$L/$x.log" | tail -1 | awk '{printf "%.2f GB", $1/1e9}')"
    commit_cell "$x"
  fi
  hold; rref "$x" && kaud "$x" fp32 && orac "$x" force; commit_cell "$x"
}
held_cell() {
  hold; kaud "$1" fp32 && orac "$1"; push_paths "held $1" "$OUTD/kaudit/$1.json" "$OUTD/oracle8/$1.json" "$L"
}

LIST=${*:-"S1 SCREEN cut_s0 cut_s1 cut_sX rand_s0 rand_s1 EXT LAW"}  # order: Felix #33786
for c in $LIST; do
  case $c in
    S1) for n in bpda_s0 bpda_s1; do hold; kaud $n fp32; hold; kaud $n bf16; push_paths "step1 $n" "$OUTD/kaudit/$n.json" "$OUTD/kaudit_bf16/$n.json" "$L"; done ;;
    SCREEN) screen || { log "screen failed: box stops"; exit 1; } ;;
    cut_s0) main_cell cut_s0 inputs/parent17/switch_s0_adapter.pt 0 ;;
    cut_s1) main_cell cut_s1 inputs/parent17/switch_s1_adapter.pt 1 ;;
    cut_sX) w=$($PY -c "import json; print(json.load(open('$OUTD/screen/screen.json'))['pick'])") || { log "FAILED: no screen pick"; continue; }
            main_cell cut_sX "$(adapter_of $w)" 2 ;;
    EXT) ext_cell cut_s0 inputs/parent17/switch_s0_adapter.pt 0
         ext_cell cut_s1 inputs/parent17/switch_s1_adapter.pt 1
         w=$($PY -c "import json; print(json.load(open('$OUTD/screen/screen.json'))['pick'])") && ext_cell cut_sX "$(adapter_of $w)" 2 ;;
    LAW) for n in bpda_s0 bpda_s1 bpda_s2 switch_s0 switch_s1 switch_s2 k6_s0 k6_s1 k6_s2 l0_s0 l0_s1 l0f_s0 l0f_s1 t1_s0 t1_s1 t1_s2; do held_cell $n; done ;;
    rand_s0) ctrl_cell rand_s0 inputs/parent17/switch_s0_adapter.pt 0 ;;
    rand_s1) ctrl_cell rand_s1 inputs/parent17/switch_s1_adapter.pt 1 ;;
    *) log "unknown step $c" ;;
  esac
done
log "BOX DONE [$LIST]"
