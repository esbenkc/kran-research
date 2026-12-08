#!/bin/bash
# The whole experiment, in the frozen order. Run from the project dir: bash run_all.sh
set -u
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
PY="uv run --with torch==2.15.0 --with transformers==5.27.0 --with pyarrow python"
D=data
mkdir -p $D/logs
step() { echo "== $(TZ=Europe/Copenhagen date '+%H:%M:%S') $*"; }
run_arm() {  # arm seed ; one retry with the identical config if the process died before summary.json
  for try in 1 2; do
    step "train $1 $2 (try $try)"
    $PY code/train.py $1 $2 $D > $D/logs/train_$1$2.log 2>&1
    [ -f $D/runs/$1$2/summary.json ] && { step "done $1 $2: $(tail -1 $D/logs/train_$1$2.log | cut -c1-200)"; return 0; }
    step "FAILED $1 $2: $(tail -3 $D/logs/train_$1$2.log)"
  done
  return 1
}
[ -f $D/tokens/data_meta.json ] || { step prep; $PY code/prep.py $D/tokens > $D/logs/prep.log 2>&1 || exit 1; }
[ -f $D/cache/teacher_train_h.npy ] || { step teacher_cache; $PY code/teacher_cache.py $D 1600 > $D/logs/teacher_cache.log 2>&1 || exit 1; }
[ -f $D/refs/refs.json ] || { step refs; $PY code/refs.py $D > $D/logs/refs.log 2>&1 || exit 1; }
step "refs: $(python3 -c "import json;r=json.load(open('$D/refs/refs.json'));print('untouched',r['untouched']['share'],'kl',r['untouched']['kl_mean'],'teacher',r['teacher']['share'],'sibling',r['qwen3_1p7b_sibling']['share'],'F4',r['F4_s_proj'])")"
[ -f $D/runs/mse0/summary.json ] || run_arm mse 0 || exit 1
M1=$(python3 -c "import json;r=json.load(open('$D/refs/refs.json'));s=json.load(open('$D/runs/mse0/summary.json'));x=s['final']['share']/r['untouched']['share'];print('PASS' if x<=0.75 else 'FAIL', round(x,4))")
step "M1 midterm: $M1"
case "$M1" in FAIL*) touch $D/HOLD_M1; step "M1 failed: no KL/HARD run starts (PREREG midterm). Tove decides."; exit 3;; esac
for a in "kl 0" "hard 0" "kl 1" "hard 1" "kl 2" "hard 2" "mse 1"; do
  set -- $a
  [ -f $D/HOLD ] && { step "HOLD file present, stopping"; exit 4; }
  [ -f $D/runs/$1$2/summary.json ] || run_arm $1 $2
done
step analyze
$PY code/analyze.py $D > $D/logs/analyze.log 2>&1; tail -40 $D/logs/analyze.log
step ALLDONE
