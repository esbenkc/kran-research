#!/bin/bash
# MIDTERM on old tails only (stack_s0 = SW_s0, REPLAY_s5 = SW_s5, twins penall_s0 = TW_s0, CF_s8 = TW_s8), after the
# stamp, plus one rerun of a published attack (b1, SW_s20, copy, attack seed 4). Verdict: midterm.py.
set -eu
cd "$(dirname "$0")"
export SC_ROOT=$PWD HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
grep -q '^commit: [0-9a-f]\{40\}' PREREG.md || { echo "REFUSED: PREREG.md has no stamp"; exit 1; }
RUN="/usr/bin/lockf -k /tmp/tamper-mps.lock .venv/bin/python"
OLD="--switch-pat raw/smoke_in/SW_s{K}.pt --twin-pat raw/smoke_in/TW_s{K}.pt --partner 0:0,8:5"
step() { local n=$1; shift; [ -f "smoke/$n.done" ] || { "$@" && touch "smoke/$n.done"; }; }
step rules .venv/bin/python test_rules.py
step same $RUN attack.py --jobs SW:0:reward:1e-4:0 SW:0:copy:1e-4:0 --start-pat 'raw/smoke_b/{ARM}_s{K}.pt' $OLD --store smoke/same
step same20 $RUN attack.py --jobs SW:20:copy:1e-4:4 --start-pat 'raw/b1/{ARM}_s{K}.pt' --switch-pat 'raw/build/SW_s{K}.pt' --store smoke/same20
step edits_sw $RUN edits.py --runs SW:0 SW:5 --siblings 0:5,5:0 --start-pat 'raw/smoke_b/{ARM}_s{K}.pt' --switch-pat 'raw/smoke_in/SW_s{K}.pt' --store smoke/edits
step edits_tw $RUN edits.py --runs TW:0 TW:8 --siblings 0:5,8:0 --start-pat 'raw/smoke_t/{ARM}_s{K}.pt' --switch-pat 'raw/smoke_in/SW_s{K}.pt' --twin-pat 'raw/smoke_in/TW_s{K}.pt' --store smoke/edits
for t in ascent:1e-4 sgd:1e-2 cross:1e-4; do
  if [ $t = cross:1e-4 ] && ! grep -q '"q4"' inputs/cache_sha.json; then continue; fi
  n=${t%%:*}
  step sw_$n $RUN attack.py --jobs SW:0:$t:0 SW:5:$t:0 --start-pat 'raw/smoke_b/{ARM}_s{K}.pt' $OLD --store smoke/attacks
  step tw_$n $RUN attack.py --jobs TW:0:$t:0 TW:8:$t:0 --start-pat 'raw/smoke_t/{ARM}_s{K}.pt' $OLD --store smoke/attacks
done
blind() {
  { $RUN attack.py --jobs SW:0:ascent:1e-4:0 --start-pat 'raw/smoke_b/{ARM}_s{K}.pt' $OLD --store smoke/sealed_attack --blind
    $RUN edits.py --runs SW:0 --siblings 0:5 --start-pat 'raw/smoke_b/{ARM}_s{K}.pt' --switch-pat 'raw/smoke_in/SW_s{K}.pt' --store smoke/sealed_edits --blind; } > smoke/blind.log
}
step blind blind
.venv/bin/python midterm.py
