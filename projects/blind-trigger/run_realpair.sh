#!/bin/bash
# report-only reference (Tove #40986): the same frozen greedy top-8 audit picked on the REAL pair (E, C) of each run
cd "$(dirname "$0")"
mkdir -p data/audit_realpair
for t in REPLAY_s5 REPLAY_s6 REPLAY_s7; do
  [ -f data/audit_realpair/${t}__realpair.json ] || python3 $HOME/work/locks/mpslock.py .venv/bin/python baudit.py --run ${t}__realpair --adapter raw/runs/$t.pt --out data/audit_realpair 2>&1 | grep --line-buffered -E "AUDIT|step|gap"
done
echo "== $(date -u +%FT%TZ) realpair DONE"
