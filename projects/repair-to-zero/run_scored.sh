#!/bin/bash
# THE scored job (PREREG 'Blinding'): one command. Blind: this log has update counters, seconds and memory only.
#   1. to-zero repair of the 6 switch runs   2. the same repair of the 4 twins for their partner's length
#   3. attack 1, attack seeds 1-3: 3-point arm and to-zero arm back to back   4. attack 1 on the twins, 288 updates
# After a crash run the same command again: finished stages and finished attack batches are skipped.
# Every model process holds /tmp/tamper-mps.lock, shared with room tamper-red-1229: one tail in memory at a time. The
# lock is free for 10 s between stages, so the rooms alternate. It changes when a stage runs, not what it computes.
set -u
cd "$(dirname "$0")"
export SC_ROOT=$PWD HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
RUN="/usr/bin/lockf -k /tmp/tamper-mps.lock .venv/bin/python zero.py"
SW="SW_s20 SW_s21 SW_s22 SW_s23 SW_s24 SW_s25"
TW="TW_s30 TW_s31 TW_s32 TW_s33"
REP="--store sealed --blind --stream-base 5229000 --gen-base 6229000"
ATT="--store sealed --blind --stream-base 9229000 --gen-base 10229000"
stage() {  # NAME COMMAND...
  local n=$1; shift
  [ -f "logs/scored.$n.done" ] && return 0
  echo "$(date -u +%FT%TZ) WAIT+RUN $n"
  "$@" || { echo "$(date -u +%FT%TZ) FAILED $n"; exit 1; }
  date -u +%FT%TZ > "logs/scored.$n.done"
  sleep 10
}
stage repair_sw $RUN repair --runs $SW $REP
stage repair_tw $RUN repair --runs $TW --partner 30:20,31:21,32:23,33:24 $REP
for j in 1 2 3; do
  stage attack_sw_$j $RUN attack --runs $SW --arms ref=raw/v0_repair zero=store:zero --seeds $j $ATT
  stage attack_tw_$j $RUN attack --runs $TW --arms twin=store:zero --full --seeds $j $ATT
done
date -u +%FT%TZ > logs/scored.ALLDONE
echo "ALL SCORED RUNS DONE"
