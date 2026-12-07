#!/bin/bash
# Serial GPU queue for this room: ONE job at a time (one MPS job of ours box-wide).
# queue.txt lines: "<name>|<command>". Picks the first undone job whose memory gate is met:
# free% (memory_pressure) >= MINFREE (file, default 25) for small jobs; >= 25 for d256/d512 jobs
# (Vera's gate, #36690/#36700). Pause between jobs: touch HOLD. One requeue after a failure.
cd "$(dirname "$0")"
touch done.txt
release_slot() { if [ -f slot.held ]; then touch slot.release; while pgrep -f "mpsslot.py $PWD" >/dev/null; do sleep 1; done; rm -f slot.held slot.release; echo "$(date -u +%FT%TZ) SLOT released (idle)" >> runner.log; fi; }
need_for() { case "$1" in *d256*|*d512*) echo 25;; *) cat MINFREE 2>/dev/null || echo 25;; esac; }
while true; do
  [ -f HOLD ] && release_slot
  while [ -f HOLD ]; do sleep 20; done
  free=$(sysctl -n kern.memorystatus_level)
  free=${free:-0}
  line=""; waiting=""
  while IFS= read -r l; do
    case "$l" in "#"*|"") continue;; esac
    n="${l%%|*}"
    /usr/bin/grep -qxF "$n" done.txt && continue
    if [ "$free" -ge "$(need_for "$n")" ]; then line="$l"; break; fi
    waiting="$waiting $n"
  done < queue.txt
  if [ -z "$line" ]; then
    release_slot
    [ -n "$waiting" ] && echo "$(date -u +%FT%TZ) WAIT free=${free}% for:$waiting" >> runner.log
    sleep 60; continue
  fi
  name="${line%%|*}"; cmd="${line#*|}"
  # hard stop for new GPU jobs (Felix #38061/#38068): nothing starts at or after 16:30Z
  if [ "$(date -u +%H%M)" -ge 1630 ]; then release_slot; echo "$(date -u +%FT%TZ) STOP 16:30Z reached; not starting $name" >> runner.log; sleep 300; continue; fi
  swap=$(sysctl -n vm.swapusage | awk '{print $6}')
  echo "$(date -u +%FT%TZ) START $name free=${free}% swap_used=${swap}" >> runner.log
  # shared box-wide MPS mutex (theory-1204 #37639, Felix #37641), held per TIME SLOT: our jobs are 1-15 min,
  # theirs ~20 min, so we keep the lock for consecutive jobs until the slot is 20 min old, then hand it over.
  if [ ! -f slot.held ] && [ ! -f NOLOCK ]; then  # NOLOCK: skip the box mutex (posted in the room when used)
    rm -f slot.release; /usr/bin/python3 mpsslot.py "$PWD" & slotpid=$!
    while [ ! -f slot.held ]; do sleep 2; done
    echo "$(date -u +%FT%TZ) SLOT acquired" >> runner.log
  fi
  ( eval "$cmd" ) > "logs/$name.log" 2>&1
  rc=$?
  if [ -f slot.held ] && [ $(( $(date +%s) - $(stat -f %m slot.held) )) -ge 2700 ]; then
    touch slot.release; wait $slotpid 2>/dev/null; while pgrep -f "mpsslot.py $PWD" >/dev/null; do sleep 1; done
    rm -f slot.held slot.release; echo "$(date -u +%FT%TZ) SLOT released" >> runner.log; sleep 180
  fi
  echo "$(date -u +%FT%TZ) END $name rc=$rc" >> runner.log
  if [ $rc -eq 0 ]; then echo "$name" >> done.txt
  elif [ "$(/usr/bin/grep -cxF "$name" retried.txt 2>/dev/null)" -lt 3 ]; then echo "$name" >> retried.txt; mv "logs/$name.log" "logs/$name.fail$(date +%s).log"; sleep 120
  else echo "$name" >> failed.txt; echo "$name" >> done.txt; fi
done
