#!/bin/bash
# J1 (PREREG): ONE process. Status: REP s0-2 (stop-rule repair) + yoked PEN s0-1, resume to 2,944 (window 1,472).
# Report-only long-repair arm: LONG s0-2 + PLONG s0-1, fixed 1,024-update repair, resume to 1,472.
# Wall-stop 05:15 UTC = 21:15 PST (censors only what is still running). Rerun with --resume to continue.
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
mkdir -p logs
exec .venv/bin/python rr.py --runs REP:0:2944 REP:1:2944 REP:2:2944 PEN:0:2944 PEN:1:2944 \
  LONG:0:1472 LONG:1:1472 LONG:2:1472 PLONG:0:1472 PLONG:1:1472 --wall-stop 2026-12-18T05:15 "$@"
