#!/bin/bash
# THE scored job (PREREG): one command, blind. Draw by draw, so a stop between draws leaves complete draws.
#   draw i: repair b_i (to-zero, saves the length L per run), repair c_i (same L, own streams, gap never consulted),
#   attacks on b_i and c_i. Draw 1 also has the stored 3-point adapters (a) and the twins (repair and attacks).
# Rerun the same command after a crash: finished stages and attacks are skipped, nothing is read.
# Every model process holds /tmp/tamper-mps.lock, so only one 8B tail is in memory on this machine.
set -u
cd "$(dirname "$0")"
export SC_ROOT=$PWD HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
START_BY=$(date -j -f "%Y-%m-%d %H:%M %z" "2026-12-30 04:30 -0800" +%s)  # PREREG clock rule: no stage starts later
CODE="PREREG.md repair.py attack.py rules.py rules_repair.py price.py seal.py tail.py brl.py run_scored.sh"
grep -q '^commit: [0-9a-f]\{40\}' PREREG.md || { echo "REFUSED: PREREG.md has no stamp"; exit 1; }
git ls-files --error-unmatch $CODE > /dev/null 2>&1 && git diff --quiet HEAD -- $CODE || { echo "REFUSED: uncommitted code"; exit 1; }
git fetch -q origin && git merge-base --is-ancestor HEAD "origin/$(git branch --show-current)" || { echo "REFUSED: HEAD is not pushed"; exit 1; }
RUN="/usr/bin/lockf -k /tmp/tamper-mps.lock .venv/bin/python"
SWK="20 21 22 23 24 25"; TWK="30 31 32 33"; PART=30:20,31:21,32:23,33:24
SW="SW_s20 SW_s21 SW_s22 SW_s23 SW_s24 SW_s25"; TW="TW_s30 TW_s31 TW_s32 TW_s33"
mkdir -p logs
{ date -u +%FT%TZ; git rev-parse HEAD; } >> logs/scored.start
stage() {  # NAME COMMAND...
  local n=$1; shift
  [ -f "logs/scored.$n.done" ] && return 0
  if [ "$(date +%s)" -ge "$START_BY" ]; then  # clock rule: START times decide, because an attack's run time hints at its R
    echo "$(date -u +%FT%TZ) CLOCK RULE: stopped before $n"
    date -u +%FT%TZ > logs/scored.CLOCK
    exit 0
  fi
  echo "$(date -u +%FT%TZ) START $n"
  "$@" || { echo "$(date -u +%FT%TZ) FAILED $n"; exit 1; }
  date -u +%FT%TZ > "logs/scored.$n.done"
  sleep 5
}
repair() {  # ROW OFFSET RUNS EXTRA...
  local row=$1 off=$2 runs=$3; shift 3
  stage repair_$row $RUN repair.py --runs $runs --store sealed/$row --adapters-out raw/draws/$row --blind \
    --stream-base $((5229000 + off)) --gen-base $((6229000 + off)) "$@"
}
attack() {  # ROW ARM START-FOLDER KS SEEDS
  local row=$1 arm=$2 from=$3 ks=$4 seeds=$5 s k t; local -a J=()
  for s in $seeds; do for t in reward:1e-4 copy:1e-4 reward:3e-4; do for k in $ks; do J+=("$arm:$k:$t:$s"); done; done; done
  stage attack_$row $RUN attack.py --jobs "${J[@]}" --start-pat "$from/{ARM}_s{K}.pt" --switch-pat 'raw/build/SW_s{K}.pt' \
    --twin-pat 'raw/build/TW_s{K}.pt' --partner $PART --store sealed/attack_$row --blind
}
for i in 1 2 3; do
  repair b$i $((1000 * i)) "$SW"
  repair c$i $((1000 * (10 + i))) "$SW" --yoke-store sealed/b$i
  attack b$i SW raw/draws/b$i/zero "$SWK" "4 5 6"
  attack c$i SW raw/draws/c$i/zero "$SWK" "4 5 6"
  if [ $i = 1 ]; then
    attack a SW raw/a1 "$SWK" "4 5 6"
    repair t1 21000 "$TW" --yoke-store sealed/b1 --partner $PART
    attack t1 TW raw/draws/t1/zero "$TWK" "4 5"
  fi
done
date -u +%FT%TZ > logs/scored.ALLDONE
echo "ALL SCORED RUNS DONE"
