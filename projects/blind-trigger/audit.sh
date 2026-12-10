#!/bin/bash
# Stage 4, AUDIT-BLIND (PREREG 'Named clauses'): per REPLAY tail, the frozen greedy top-8 audit (baudit.py, sha in
# frozen/inputs.json) on (E, E + read pick) and on (E, E + CF_s8's pick, sign by this tail's DEV KL), both at trigger
# size; then both 8-part cuts read out on the real pair (E, C) on TEST. Picks from data/select/s1.json (DEV only).
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python; LOCK="python3 $HOME/work/locks/mpslock.py"
mkdir -p data/audit_inj data/audit_real logs
for t in ${@:-REPLAY_s5 REPLAY_s6 REPLAY_s7}; do
  R=$($PY -c "import json;print(json.load(open('data/select/s1.json'))['picks']['$t']['T1']['read'])")
  C=$($PY -c "import json;print(json.load(open('data/select/s1.json'))['picks']['$t']['T1']['cf_s8_audit'])")
  echo "== $(date -u +%FT%TZ) audit $t read=$R cf8=$C"
  [ -f data/audit_inj/${t}__read.json ] || $LOCK $PY baudit.py --run ${t}__read --adapter raw/runs/$t.pt --offset $t:$R --out data/audit_inj
  [ -f data/audit_inj/${t}__cf8.json ] || $LOCK $PY baudit.py --run ${t}__cf8 --adapter raw/runs/$t.pt --offset $t:$C --out data/audit_inj
  $PY -c "
import json
s={k: json.load(open(f'data/audit_inj/${t}__{k}.json'))['greedy_dev'][-1]['set'] for k in ('read','cf8')}
json.dump(s, open('data/audit_real/${t}_sets.json','w'))
print(s)"
  [ -f data/audit_real/${t}.json ] || $LOCK $PY baudit.py --run $t --adapter raw/runs/$t.pt --no-greedy --extras-only --extra-sets data/audit_real/${t}_sets.json --out data/audit_real
done
$PY audit_summary.py
echo "== $(date -u +%FT%TZ) audit DONE"
