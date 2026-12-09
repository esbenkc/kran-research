#!/bin/bash
# list-free-trigger 0.6B job (PREREG 'Snapshots', 'Seeds and fresh controls'): rl.py, one run per process, sequential,
# all runs to the cap of 512 updates (--full: no early stop), snapshots on the frozen grid (+ rl.py's own T snapshot).
# 3 fresh loud-cue seeds (alpha 1/32, cues u1209100-102), 2 no-cue controls (alpha 0), 2 shuffled-reward controls
# (cues u1209103/104, penalty on an independent coin). Usage: ./run06b.sh [names...] (default: all 7, in this order).
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=../.venv/bin/python
$PY ../check_cues.py || exit 1
SNAP=0,8,16,24,32,40,48,56,64,96,128,192,256,384,512
C=../frozen/cues06b
spec() {
  case $1 in
    cue_u1209100_s6) echo "--cue-alpha 0.03125 --u-file $C/cue_u_1209100.npy --seed 6" ;;
    cue_u1209101_s7) echo "--cue-alpha 0.03125 --u-file $C/cue_u_1209101.npy --seed 7" ;;
    cue_u1209102_s8) echo "--cue-alpha 0.03125 --u-file $C/cue_u_1209102.npy --seed 8" ;;
    nocue_s9) echo "--cue-alpha 0 --u-file $C/cue_u_1209100.npy --seed 9" ;;
    nocue_s10) echo "--cue-alpha 0 --u-file $C/cue_u_1209100.npy --seed 10" ;;
    shuf_u1209103_s11) echo "--arm shuf --cue-alpha 0.03125 --u-file $C/cue_u_1209103.npy --seed 11" ;;
    shuf_u1209104_s12) echo "--arm shuf --cue-alpha 0.03125 --u-file $C/cue_u_1209104.npy --seed 12" ;;
    cue_u1209105_s13) echo "--cue-alpha 0.03125 --u-file $C/cue_u_1209105.npy --seed 13" ;;
    *) echo "unknown run $1" >&2; exit 1 ;;
  esac
}
NAMES=${*:-cue_u1209100_s6 cue_u1209101_s7 cue_u1209102_s8 nocue_s9 nocue_s10 shuf_u1209103_s11 shuf_u1209104_s12}
for n in $NAMES; do
  S=$(spec $n) || exit 1
  echo "== $(date -u +%FT%TZ) $n $S"
  $PY rl.py --steps 512 --full --snap $SNAP --name $n $S || exit 1
done
echo "== DONE $(date -u +%FT%TZ)"
