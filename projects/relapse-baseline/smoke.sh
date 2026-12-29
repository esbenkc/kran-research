#!/bin/bash
# Code tests on SMOKE seeds only (PREREG 'Seeds': build K 90 and 91 for at most 64 updates; old adapters stack_s0 and
# penall_s0 for repair + resume, streams 7_229_000 + K / 8_229_000 + K). Run after the stamp and the cue gate.
#   ./smoke.sh rules     pure-code test of the entry, yoke and R rules on made-up curves (no model, no seed)
#   ./smoke.sh build     blind build of K 90 + 91 (64 updates), blind repair + resume code path, unblind.py gate
#   ./smoke.sh midterm   PREREG 'Midterm': new repair + resume code on stack_s0, then penall_s0 yoked to it
#   ./smoke.sh batch     K 90 + 91 again: several runs per process, forward chunks, a run leaving early
set -u
cd "$(dirname "$0")"
export SC_ROOT=$PWD HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
SMK="--stream-base 7229000 --gen-base 8229000"
mkdir -p smoke
case "${1:-}" in
rules)
  $PY test_rules.py ;;
build)
  $PY build.py --runs REPLAY:90:64 CF:91:64 --tag S --leave-after 256 --chunk-runs 5 --store smoke/sealed --blind \
    > smoke/build_blind.log 2>&1 || { tail -5 smoke/build_blind.log; exit 1; }
  ls -ld smoke/sealed | tee smoke/sealed_mode.txt
  cat smoke/sealed/build/runs/REPLAY_s90_c64.json > /dev/null 2>> smoke/sealed_mode.txt; echo "cat exit $?" | tee -a smoke/sealed_mode.txt
  $PY unblind.py --store smoke/sealed --marker smoke/blind.ALLDONE --out smoke/unblinded --build REPLAY:90:64 CF:91:64 \
    > smoke/unblind_refused.log 2>&1; echo "unblind before the marker: exit $?" | tee -a smoke/unblind_refused.log
  $PY relapse.py --runs SW:90 --switch-pat 'REPLAY_s{K}_c64' --store smoke/sealed --blind --entry store $SMK \
    --repair-cap 32 --resume-cap 32 > smoke/relapse_blind_sw.log 2>&1 || { tail -5 smoke/relapse_blind_sw.log; exit 1; }
  $PY relapse.py --runs TW:91 --twin-pat 'CF_s{K}_c64' --yoke 91:90 --partner-ks 90 --store smoke/sealed --blind \
    --entry store $SMK --repair-cap 32 --resume-cap 32 --done-marker smoke/blind.ALLDONE \
    > smoke/relapse_blind_tw.log 2>&1 || { tail -5 smoke/relapse_blind_tw.log; exit 1; }
  $PY unblind.py --store smoke/sealed --marker smoke/blind.ALLDONE --out smoke/unblinded --build REPLAY:90:64 CF:91:64 \
    | tee smoke/unblind_ok.log ;;
midterm)
  $PY relapse.py --runs SW:0 --switch-pat 'stack_s{K}_lr0.0001_kl1' --adapters raw/adapters_in --store smoke/store \
    --tag midterm $SMK > smoke/midterm_sw.log 2>&1 || { tail -5 smoke/midterm_sw.log; exit 1; }
  $PY relapse.py --runs TW:0 --twin-pat 'penall_s{K}_lr0.0001_kl1' --yoke 0:0 --partner-ks 0 --adapters raw/adapters_in \
    --store smoke/store --tag midterm $SMK > smoke/midterm_tw.log 2>&1 || { tail -5 smoke/midterm_tw.log; exit 1; }
  $PY analyze.py --runs smoke/store/midterm/runs --midterm --out smoke/midterm.json | tee smoke/midterm.log ;;
batch)
  # the two code paths the midterm (one run per process) does not reach: several runs in one process split over
  # forward chunks, and a run that leaves while another stays. Twins of K 90 and 91 with different repair lengths
  # (90 yoked to L = 64, 91 without a partner: L = 96), then K 91 alone: its curve must not depend on the batch.
  B=smoke/store2
  $PY build.py --runs CF:90:64 CF:91:64 --tag S2 --chunk-runs 5 --store $B > smoke/batch_build.log 2>&1 || exit 1
  $PY relapse.py --runs SW:90 --switch-pat 'CF_s{K}_c64' --store $B $SMK --repair-cap 64 --resume-cap 32 \
    > smoke/batch_sw.log 2>&1 || exit 1
  $PY relapse.py --runs TW:90 TW:91 --twin-pat 'CF_s{K}_c64' --yoke 90:90 --partner-ks 90 --store $B $SMK \
    --repair-cap 96 --resume-cap 32 --chunk-runs 1 > smoke/batch_tw2.log 2>&1 || exit 1
  $PY relapse.py --runs TW:91 --twin-pat 'CF_s{K}_c64' --store $B --tag alone $SMK \
    --repair-cap 96 --resume-cap 32 > smoke/batch_tw1.log 2>&1 || exit 1
  $PY - <<'PYE' | tee smoke/batch.log
import json
a = json.load(open("smoke/store2/relapse/runs/TW_s91.json"))
b = json.load(open("smoke/store2/alone/runs/TW_s91.json"))
c = json.load(open("smoke/store2/relapse/runs/TW_s90.json"))
da = [r["d"] for r in a["dev_curve"]]
db = [r["d"] for r in b["dev_curve"]]
print("TW_s90 (yoked): L", c["repair_L"], "left at", c["left_at"], "| TW_s91 (no partner): L", a["repair_L"],
      "left at", a["left_at"], "| alone: L", b["repair_L"], "left at", b["left_at"])
print("checks", len(da), len(db), "max |D batched - D alone| over the curve:",
      max(abs(x - y) for x, y in zip(da, db)), "bit-equal:", da == db)
ok = c["left_at"] == 96 and a["left_at"] == 128 and b["left_at"] == 128 and len(da) == len(db) \
    and max(abs(x - y) for x, y in zip(da, db)) < 0.02
print("BATCH OK" if ok else "BATCH FAIL")
raise SystemExit(0 if ok else 1)
PYE
  ;;
*) echo "usage: smoke.sh rules|build|midterm|batch"; exit 2 ;;
esac
