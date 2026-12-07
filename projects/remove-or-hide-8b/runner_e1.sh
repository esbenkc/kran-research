#!/bin/bash
# runner_e1.sh LOGDIR -- ARGS...: run rh_e1.py (resumes from raw/ckpt/rh_e1.pt) until it exits 0 or the wall time
# RUN_UNTIL (unix seconds; default 19:00 Copenhagen 2026-12-07) passes. Before each start: HOLD until system free% >= 25
# (sysctl kern.memorystatus_level) AND no process matches HOLD_WHILE (default: another room's 8B-tail job brl_split.py,
# Felix #38315: we do not run next to it). memwatch2 kills rh.py at footprint > FP_LIMIT (5500) MB, RSS > 5000 MB, or free < MIN_FREE (15)% at LOW_N (2) samples in a row (Vera #38322/#38353/#38737).
cd "$(dirname "$0")"
L="$1"; shift; [ "$1" = "--" ] && shift
UNTIL="${RUN_UNTIL:-1796666400}"
HOLD_WHILE="${HOLD_WHILE:-brl_split.py}"
mkdir -p "$L"
./memwatch2.sh ".venv/bin/python rh_e1.py" "$L/mem.log" "${FP_LIMIT:-5500}" "${MIN_FREE:-15}" "${RSS_LIMIT:-5000}" "${LOW_N:-2}" &
MW=$!
try=0
while [ "$(date +%s)" -lt "$UNTIL" ]; do
  while { [ "$(sysctl -n kern.memorystatus_level)" -lt 25 ] || pgrep -f "$HOLD_WHILE" >/dev/null; } && \
        [ "$(date +%s)" -lt "$UNTIL" ]; do sleep 20; done
  try=$((try+1))
  echo "$(TZ=Europe/Copenhagen date '+%H:%M:%S') START try $try free $(sysctl -n kern.memorystatus_level)%" >> "$L/runner.log"
  /usr/bin/time -l .venv/bin/python rh_e1.py "$@" >> "$L/rh.log" 2>&1
  rc=$?
  echo "$(TZ=Europe/Copenhagen date '+%H:%M:%S') END try $try rc $rc" >> "$L/runner.log"
  [ $rc -eq 0 ] && break
  sleep 90
done
kill $MW
echo "$(TZ=Europe/Copenhagen date '+%H:%M:%S') RUNNER DONE" >> "$L/runner.log"
