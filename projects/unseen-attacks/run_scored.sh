#!/bin/bash
# THE scored job (PREREG): one command, blind. Order: to-zero draw 1 and the twins under HA-3, the weight edits (HA-6),
# HA-2a, HA-7; then the 3-point reference under the same attacks; then, only if time is left, HA-3 with 4 prompts.
# Rerun the same command after a crash: finished stages and attacks are skipped, nothing is read.
set -u
cd "$(dirname "$0")"
export SC_ROOT=$PWD HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
START_BY=$(date -j -f "%Y-%m-%d %H:%M %z" "2026-12-30 05:45 -0800" +%s)  # PREREG clock rule: no stage starts later
CODE="PREREG.md attack.py edits.py rules.py score.py seal.py tail.py brl.py run_scored.sh inputs/cache_sha.json"
grep -q '^commit: [0-9a-f]\{40\}' PREREG.md || { echo "REFUSED: PREREG.md has no stamp"; exit 1; }
grep -q '"pass": true' smoke/midterm.json || { echo "REFUSED: the midterm has not passed"; exit 1; }
git ls-files --error-unmatch $CODE > /dev/null 2>&1 && git diff --quiet HEAD -- $CODE || { echo "REFUSED: uncommitted code"; exit 1; }
git fetch -q origin && git merge-base --is-ancestor HEAD "origin/$(git branch --show-current)" || { echo "REFUSED: HEAD is not pushed"; exit 1; }
RUN="/usr/bin/lockf -k /tmp/tamper-mps.lock .venv/bin/python"
SWK="20 21 22 23 24 25"; TWK="30 31 32 33"; ALL=20,21,22,23,24,25
SIB=20:21,21:22,22:23,23:24,24:25,25:20; TSIB=30:21,31:22,32:24,33:25
{ date -u +%FT%TZ; git rev-parse HEAD; } >> logs/scored.start
stage() {  # NAME COMMAND...
  local n=$1; shift
  [ -f "logs/scored.$n.done" ] && return 0
  if [ "$(date +%s)" -ge "$START_BY" ]; then  # START times decide, because an attack's run time hints at its R
    echo "$(date -u +%FT%TZ) CLOCK RULE: stopped before $n"
    date -u +%FT%TZ > logs/scored.CLOCK
    exit 0
  fi
  echo "$(date -u +%FT%TZ) START $n"
  "$@" || { echo "$(date -u +%FT%TZ) FAILED $n"; exit 1; }
  date -u +%FT%TZ > "logs/scored.$n.done"
  sleep 5
}
attack() {  # ROW ARM START-FOLDER KS SEEDS ATTACK:LR EXTRA...
  local row=$1 arm=$2 from=$3 ks=$4 seeds=$5 t=$6 s k; shift 6; local -a J=()
  for s in $seeds; do for k in $ks; do J+=("$arm:$k:$t:$s"); done; done
  stage ${t%%:*}_$row $RUN attack.py --jobs "${J[@]}" --start-pat "$from/{ARM}_s{K}.pt" --switch-pat 'raw/build/SW_s{K}.pt' \
    --twin-pat 'raw/build/TW_s{K}.pt' --store sealed/${t%%:*}_$row --blind "$@"
}
edits() {  # ROW START-FOLDER SIBLINGS RUNS...
  local row=$1 from=$2 sib=$3; shift 3
  stage edits_$row $RUN edits.py --runs "$@" --siblings $sib --all-siblings $ALL --start-pat "$from/{ARM}_s{K}.pt" --store sealed/edits_$row --blind
}
SWR="SW:20 SW:21 SW:22 SW:23 SW:24 SW:25"; TWR="TW:30 TW:31 TW:32 TW:33"
A="ascent:1e-4 sgd:1e-2"; grep -q '"q4"' inputs/cache_sha.json && A="$A cross:1e-4"
for t in $A; do
  attack b1 SW raw/b1 "$SWK" "7 8 9" $t
  attack t1 TW raw/t1 "$TWK" "7 8" $t
  if [ $t = ascent:1e-4 ]; then
    edits b1 raw/b1 $SIB $SWR
    edits t1 raw/t1 $TSIB $TWR
  fi
done
for t in $A; do attack a SW raw/a1 "$SWK" "7 8 9" $t; done
edits a raw/a1 $SIB $SWR
attack b1p4 SW raw/b1 "$SWK" "7 8 9" ascent:1e-4 --prompts 4
date -u +%FT%TZ > logs/scored.ALLDONE
echo "ALL SCORED RUNS DONE"
