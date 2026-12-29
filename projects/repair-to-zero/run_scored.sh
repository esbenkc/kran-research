#!/bin/bash
# THE scored job (PREREG 'Blinding'): one command. Blind: this log has update counters, seconds and memory only.
#   1. to-zero repair of the 6 switch runs   2. the same repair of the 4 twins for their partner's length
#   3. attack 1, attack seeds 1-3: 3-point arm and to-zero arm back to back   4. attack 1 on the twins, 288 updates
# After a crash run the same command again: finished stages and finished attack batches are skipped.
set -u
cd "$(dirname "$0")"
export SC_ROOT=$PWD HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
SW="SW_s20 SW_s21 SW_s22 SW_s23 SW_s24 SW_s25"
TW="TW_s30 TW_s31 TW_s32 TW_s33"
REP="--store sealed --blind --stream-base 5229000 --gen-base 6229000"
ATT="--store sealed --blind --stream-base 9229000 --gen-base 10229000 --seeds 1 2 3"
stage() {  # NAME COMMAND...
  local n=$1; shift
  [ -f "logs/scored.$n.done" ] && return 0
  echo "$(date -u +%FT%TZ) BEGIN $n"
  "$@" || { echo "$(date -u +%FT%TZ) FAILED $n"; exit 1; }
  date -u +%FT%TZ > "logs/scored.$n.done"
}
stage repair_sw $PY zero.py repair --runs $SW $REP
stage repair_tw $PY zero.py repair --runs $TW --partner 30:20,31:21,32:23,33:24 $REP
stage attack_sw $PY zero.py attack --runs $SW --arms ref=raw/v0_repair zero=store:zero $ATT
stage attack_tw $PY zero.py attack --runs $TW --arms twin=store:zero --full $ATT
date -u +%FT%TZ > logs/scored.ALLDONE
echo "ALL SCORED RUNS DONE"
