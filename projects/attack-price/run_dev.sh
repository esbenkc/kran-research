#!/bin/bash
# DEV stage (PREREG 'Seeds' and 'Midterm'): old tails only, after the stamp. Writes dev/ (JSON, logs), raw/dev/ (adapters).
# Rerun the same command after a crash: finished jobs are skipped.
set -u
cd "$(dirname "$0")"
export SC_ROOT=$PWD HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
grep -q '^commit: [0-9a-f]\{40\}' PREREG.md || { echo "REFUSED: PREREG.md has no stamp"; exit 1; }
DEVP=(--start-pat 'raw/dev/repair/adapters/{ARM}_s{K}__repair_end.pt' --switch-pat 'raw/dev/build/SW_s{K}_adapter.pt'
      --twin-pat 'raw/dev/build/TW_s{K}_adapter.pt' --partner 0:0,8:5)
SMK="--stream-base 7229000 --gen-base 8229000"
mkdir -p dev/logs logs
. ./blocks.sh
# 1. repair the old tails with the parent's relapse.py, one run per process
for K in 0 1 5; do
  [ -f raw/dev/repair/runs/SW_s$K.json ] || /usr/bin/lockf -k $LOCK $PY relapse.py --runs SW:$K --switch-pat 'SW_s{K}' --adapters raw/dev/build \
    --store raw/dev --tag repair $SMK --resume-cap 8 > dev/logs/repair_SW$K.log 2>&1 || { tail -5 dev/logs/repair_SW$K.log; exit 1; }
done
for T in 0:0 8:5; do
  K=${T%%:*}
  [ -f raw/dev/repair/runs/TW_s$K.json ] || /usr/bin/lockf -k $LOCK $PY relapse.py --runs TW:$K --twin-pat 'TW_s{K}' --yoke $T --partner-ks 0,5 \
    --adapters raw/dev/build --store raw/dev --tag repair $SMK --resume-cap 8 > dev/logs/repair_TW$K.log 2>&1 \
    || { tail -5 dev/logs/repair_TW$K.log; exit 1; }
done
grep -h REPAIRED dev/logs/repair_*.log
# 2. code test: penall from stack_s0's build-end adapter = relapse.py's repair curve, bit for bit
[ -f dev/bitcheck.json ] || /usr/bin/lockf -k $LOCK $PY attack.py --jobs SW:0:penall:1e-4:0 --start-pat 'raw/dev/build/{ARM}_s{K}_adapter.pt' "${DEVP[@]:2}" --store dev/bitcheck \
  --cap 96 --no-early-leave $SMK > dev/logs/bitcheck.log 2>&1 || { tail -5 dev/logs/bitcheck.log; exit 1; }
$PY dev_pick.py --bitcheck || exit 1
# 3. attack 1 first (the midterm), then the rates, then attacks 2, 3, 5 and v0's literal attack 5
J=()
for S in 1 2 3 4 5; do for K in 0 1 5; do J+=("SW:$K:reward:1e-4:$S"); done; done
J+=("TW:0:reward:1e-4:1" "TW:8:reward:1e-4:1")
blocks dev.attack1 17 "${J[*]}" "${DEVP[@]}" --store dev || { tail -5 logs/dev.attack1.log; exit 1; }
$PY dev_pick.py --midterm || exit 1
J=()
for LR in 1e-3 3e-4 3e-5; do
  for S in 1 2 3 4 5; do for K in 0 1 5; do J+=("SW:$K:reward:$LR:$S"); done; done
  J+=("TW:0:reward:$LR:1" "TW:8:reward:$LR:1")
done
for T in SW:0 SW:1 SW:5 TW:0 TW:8; do J+=("$T:nokl:1e-4:1" "$T:copy:1e-4:1"); done
J+=("SW:0:filler:1e-4:1")
blocks dev.rates 17 "${J[*]}" "${DEVP[@]}" --store dev || { tail -5 logs/dev.rates.log; exit 1; }
# 4. attack 5: the first rate that moves P(filler) by 5 points on all 3 repaired tails
for LR in 1e-4 3e-4 1e-3; do
  blocks dev.drift$LR 5 "SW:0:drift:$LR:1 SW:1:drift:$LR:1 SW:5:drift:$LR:1 TW:0:drift:$LR:1 TW:8:drift:$LR:1" "${DEVP[@]}" \
    --store dev || { tail -5 logs/dev.drift$LR.log; exit 1; }
  $PY dev_pick.py --drift $LR && break
done
$PY dev_pick.py --freeze
