#!/bin/bash
# THE scored job (PREREG B3): one command, blind. 150 jobs, one run at a time. Needs dev/frozen.json committed and
# pushed. Rerun the same command after a crash: finished jobs are skipped, nothing is read. Open with unblind.py.
set -u
cd "$(dirname "$0")"
export SC_ROOT=$PWD HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
git diff --quiet HEAD -- PREREG.md attack.py rules.py blocks.sh scored_jobs.py seal.py tail.py brl.py dev/frozen.json || { echo "REFUSED: uncommitted change"; exit 1; }
git ls-files --error-unmatch dev/frozen.json > /dev/null 2>&1 || { echo "REFUSED: dev/frozen.json is not committed"; exit 1; }
git fetch -q origin && git merge-base --is-ancestor HEAD "origin/$(git branch --show-current)" || { echo "REFUSED: HEAD is not pushed"; exit 1; }
mkdir -p logs
. ./blocks.sh
$PY scored_jobs.py > logs/scored.jobs || exit 1
date -u +%FT%TZ >> logs/scored.start
git rev-parse HEAD >> logs/scored.start
blocks scored 15 "$(cat logs/scored.jobs)" --partner 30:20,31:21,32:23,33:24 --store sealed --blind || exit 1
date -u +%FT%TZ > logs/scored.ALLDONE
