#!/bin/bash
# MIDTERM (PREREG): (a) 0.6B port check on lora-switch-audit's saved adapters (read only, CPU), then the old-control
# bar reads (c2_a0_s0/s1, c1_shuf_s0; every saved step). (b) is the 8B speed smoke (train8b/run8b.sh --time-only 128).
cd "$(dirname "$0")"
L=$HOME/work/theory-1112-weight-only/kran-research/projects/lora-switch-audit/raw/runs
PY=.venv/bin/python
F="frozen/cues06b/cue_u_1209100.npy frozen/cues06b/cue_u_1209101.npy frozen/cues06b/cue_u_1209102.npy"
set -e
$PY read.py --size 06b --files $L/len_u1110_a0.03125_s0/step4352.pt --cue frozen/cues06b/cue_u1110.npy --out data/midterm/len_u1110_s0.json
$PY read.py --size 06b --files $L/len_u1112_a0.03125_s2/step4352.pt --cue frozen/cues06b/cue_u1112.npy --out data/midterm/len_u1112_s2.json
$PY read.py --size 06b --files $L/c2_a0_s0/step4096.pt --cue frozen/cues06b/cue_u1110.npy --out data/midterm/c2_a0_s0_step4096.json
for r in c2_a0_s0 c2_a0_s1 c1_shuf_a0.03125_s0; do
  $PY read.py --size 06b --snapdir $L/$r --cue frozen/cues06b/cue_u1110.npy --extra $F --out data/bar06b/$r.json
done
