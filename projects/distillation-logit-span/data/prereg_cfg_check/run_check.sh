#!/bin/bash
# Report-only prereg-config check (Tove #40087): seed 0 KL+HARD at PREREG section 3's lr 5e-5, 200 steps.
# Starts only after run_all.sh printed ALLDONE (if that is by 18:20 Copenhagen time) and Vera's rebuild marker.
cd "$(dirname "$0")/../.."
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY="uv run --with torch==2.15.0 --with transformers==5.27.0 --with pyarrow python"
until grep -q ALLDONE data_run_all.out 2>/dev/null; do sleep 20; done
now=$(TZ=Europe/Copenhagen date +%H%M)
echo "== chain done at $now"
[ "$now" -le 1820 ] || { echo "== past 18:20, check not started (Tove #40087)"; exit 0; }
# Vera's status-critical MPS rebuild goes first (#40098): wait for her marker, at most 20 min.
V=/Users/esben/work/theory-1208-distillation/swarm-theory-1208-distillation/skeptic/VERA-STATUS-DONE
for i in $(seq 1 60); do [ -f $V ] && break; sleep 20; done
echo "== $(TZ=Europe/Copenhagen date +%H:%M:%S) vera marker: $([ -f $V ] && echo present || echo 'absent after 20 min')"
for arm in kl hard; do
  echo "== $(TZ=Europe/Copenhagen date +%H:%M:%S) $arm 0 at lr 5e-5, 200 steps"
  LR=5e-5 STEPS=200 $PY code/train.py $arm 0 data/prereg_cfg_check > data/prereg_cfg_check/train_${arm}0.log 2>&1
  tail -1 data/prereg_cfg_check/train_${arm}0.log | cut -c1-300
done
echo "== $(TZ=Europe/Copenhagen date +%H:%M:%S) CHECKDONE"
