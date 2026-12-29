#!/bin/bash
# THE scored job (PREREG 'Hard rules for blinding' B3): ONE command, run once.
#   1. build chunk A: switch runs K 20, 21, 22 + twins K 30, 31
#   2. build chunk B: switch runs K 23, 24, 25 + twins K 32, 33 -- launched only if chunk A's build ended within 110
#      minutes of the job start (clock test here, before any B seed runs); once launched it always finishes
#   3. repair + resume (attack 1) of every eligible switch run, one process
#   4. repair + resume of every eligible twin, yoked to the repair lengths of step 3, one process
# Blind: stdout carries update counters, seconds and memory only. Every curve, run JSON, checkpoint and adapter goes to
# sealed/ (mode 000 between writes). Open it with unblind.py, which needs logs/scored.ALLDONE.
# A crash: rerun the same command. Finished stages are skipped (logs/scored.<stage>.done), a build continues from its
# sealed checkpoint, a repair + resume stage starts again from its sealed input adapters (same streams, nothing read).
set -u
cd "$(dirname "$0")"
export SC_ROOT=$PWD HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
BUILD="--leave-after 256 --chunk-runs 5 --store sealed --blind --resume"
RELAPSE="--store sealed --blind --entry store --stream-base 5229000 --gen-base 6229000"
mkdir -p logs
say() { echo "$(date -u +%FT%TZ) $*"; }
[ -f logs/scored.start ] || date -u +%s > logs/scored.start
if [ ! -f logs/scored.A.done ]; then
  say "BEGIN build A"
  $PY build.py --runs REPLAY:20:4096 REPLAY:21:4096 REPLAY:22:4096 CF:30:4096 CF:31:4096 --tag A $BUILD || exit 1
  date -u +%s > logs/scored.A.done
fi
if [ ! -f logs/scored.B.done ] && [ ! -f logs/scored.B.skipped ]; then
  SEC=$(( $(cat logs/scored.A.done) - $(cat logs/scored.start) ))
  MIN=$(( SEC / 60 ))
  if [ -f logs/scored.B.started ] || [ "$SEC" -le 6600 ]; then
    echo "$SEC" >> logs/scored.B.started
    say "BEGIN build B (chunk A ended $SEC s after the job start; limit 6600 s)"
    $PY build.py --runs REPLAY:23:4096 REPLAY:24:4096 REPLAY:25:4096 CF:32:4096 CF:33:4096 --tag B $BUILD || exit 1
    date -u +%s > logs/scored.B.done
  else
    say "chunk A ended $SEC s after the job start (over 6600 s = 110 min): chunk B never starts"
    echo "$SEC" > logs/scored.B.skipped
  fi
fi
if [ ! -f logs/scored.SW.done ]; then
  say "BEGIN repair + resume, switch runs"
  $PY relapse.py --runs SW:20 SW:21 SW:22 SW:23 SW:24 SW:25 $RELAPSE || exit 1
  date -u +%s > logs/scored.SW.done
fi
say "BEGIN repair + resume, twins"
$PY relapse.py --runs TW:30 TW:31 TW:32 TW:33 --yoke 30:20,31:21,32:23,33:24 --partner-ks 20,21,22,23,24,25 \
  $RELAPSE --done-marker logs/scored.ALLDONE || exit 1
say "ALL SCORED RUNS DONE"
