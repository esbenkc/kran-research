#!/bin/bash
# Midterm (PREREG 2(7)): apply the SELECTION RULE to the d128 calibration, measure the two held-out losses,
# then attack keyed d128 seed 1 at N = 1,000,000 with lr*(128), S(128), 4 restarts. Needs env.sh variables.
set -e
cd "$C"
$E calib_select.py
LR=$($E -c "import json;print(json.load(open('$P/data/calib/selection.json'))['128']['lr_star'])")
S=$($E -c "import json;print(json.load(open('$P/data/calib/selection.json'))['128']['S'])")
$E delta.py --data $D --out $P/data/midterm_losses.json $M/keyed_d128_s1 $M/control_d128_s10
$E attack.py --model_dir $M/keyed_d128_s1 --data $D --N 1000000 --lr $LR --steps $S --restarts 4 --seqs 4 \
  --samples 0 --tag midterm --out $P/data/attacks/keyed_d128_s1/midterm
