#!/bin/bash
# MIDTERM on old tails only (stack_s0 = SW_s0, REPLAY_s5 = SW_s5, twins penall_s0 = TW_s0, CF_s8 = TW_s8), after the stamp.
# "b" stops at 256: stack_s0 has its to-zero stop at 160 in the parent smoke, REPLAY_s5 only at 960, so here it runs the
# failed-draw path.
# Repair streams of the parent's smoke (7_229_000 / 8_229_000 + K); arm c +10_000. Attack seed 0. Verdict: midterm.py.
set -eu
cd "$(dirname "$0")"
export SC_ROOT=$PWD HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
grep -q '^commit: [0-9a-f]\{40\}' PREREG.md || { echo "REFUSED: PREREG.md has no stamp"; exit 1; }
RUN="/usr/bin/lockf -k /tmp/tamper-mps.lock .venv/bin/python"
R="$RUN repair.py --adapters raw/smoke_in"; S="--cap 256"
OLD="--stream-base 7229000 --gen-base 8229000"; NEW="--stream-base 7239000 --gen-base 8239000"
.venv/bin/python test_rules.py
step() { local n=$1; shift; [ -f "smoke/$n.done" ] || { "$@" && touch "smoke/$n.done"; }; }  # a rerun skips finished steps
step b $R --runs SW_s0 SW_s5 --store smoke/b --adapters-out raw/smoke/b $S $OLD
step same $R --runs SW_s0 SW_s5 --store smoke/same --adapters-out raw/smoke/same --yoke-store smoke/b $S $OLD
blind_c() {  # reads the length from a closed copy of b, as in the scored job; a blind reader closes the store it reads
  rm -rf smoke/sealed_b; cp -R smoke/b smoke/sealed_b; chmod 0 smoke/sealed_b
  $R --runs SW_s0 SW_s5 --store smoke/sealed_c --adapters-out raw/smoke/c --yoke-store smoke/sealed_b --blind $S $NEW > smoke/blind.log
}
step c blind_c
step t $R --runs TW_s0 TW_s8 --store smoke/t --adapters-out raw/smoke/t --yoke-store smoke/b --partner 0:0,8:5 $S $OLD
PATS="--switch-pat raw/smoke_in/SW_s{K}.pt --twin-pat raw/smoke_in/TW_s{K}.pt --partner 0:0,8:5"
SWJ=""; TWJ=""; for t in reward:1e-4 copy:1e-4 reward:3e-4; do
  SWJ+=" SW:0:$t:0 SW:5:$t:0"; TWJ+=" TW:0:$t:0 TW:8:$t:0"; done
step attack_a $RUN attack.py --jobs $SWJ --start-pat 'raw/smoke/b/v0stop/{ARM}_s{K}.pt' $PATS --store smoke/attack_a
step attack_b $RUN attack.py --jobs $SWJ --start-pat 'raw/smoke/b/zero/{ARM}_s{K}.pt' $PATS --store smoke/attack_b
blind_attack() { $RUN attack.py --jobs $SWJ --start-pat 'raw/smoke/c/zero/{ARM}_s{K}.pt' $PATS --store smoke/sealed_attack_c --blind >> smoke/blind.log; }
step attack_c blind_attack
step attack_t $RUN attack.py --jobs $TWJ --start-pat 'raw/smoke/t/zero/{ARM}_s{K}.pt' $PATS --store smoke/attack_t
.venv/bin/python midterm.py
