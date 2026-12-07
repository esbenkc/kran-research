#!/bin/bash
# Serial GPU queue for theory-1204: ONE job at a time (one MPS job of ours box-wide).
# queue.txt lines: "<name>|<command>". Picks the first undone job whose memory gate is met:
# free% (memory_pressure) >= MINFREE (file, default 25) for small jobs; >= 25 for d256/d512 jobs
# (Vera's gate, #36690/#36700). Pause between jobs: touch HOLD. One requeue after a failure.
cd "$(dirname "$0")"
touch done.txt
need_for() { cat MINFREE 2>/dev/null || echo 25; }
while true; do
  while [ -f HOLD ]; do sleep 20; done
  # Felix #38069 / theory-1203 deal: no GPU job starts after 2026-12-07 16:30Z; non-GPU jobs (select/gate/commit) still run
  late=0; [ "$(date -u +%Y%m%d%H%M)" -ge 202612071630 ] && late=1
  free=$(sysctl -n kern.memorystatus_level)
  free=${free:-0}
  line=""; waiting=""
  while IFS= read -r l; do
    case "$l" in "#"*|"") continue;; esac
    n="${l%%|*}"
    /usr/bin/grep -qxF "$n" done.txt && continue
    if [ "$late" = 1 ]; then case "$n" in select_*|gate_*|commit_*|hold_*) ;; *) /usr/bin/grep -qxF "$n" notrun.txt 2>/dev/null || echo "$n" >> notrun.txt; continue;; esac; fi
    if [ "$free" -ge "$(need_for "$n")" ]; then line="$l"; break; fi
    waiting="$waiting $n"
  done < queue.txt
  if [ -z "$line" ]; then
    [ -f SLOT_ACTIVE ] && touch SLOT_DONE   # nothing to run: give the GPU back
    [ -n "$waiting" ] && echo "$(date -u +%FT%TZ) WAIT free=${free}% for:$waiting" >> runner.log
    sleep 60; continue
  fi
  name="${line%%|*}"; cmd="${line#*|}"
  # oracle-1205 asked for ONE MPS job box-wide until 02:45Z: until then also wait while theory-1203 (not wrapped
  # in the mutex yet) runs an MPS job. File NOPARENTWAIT disables this.
  while [ ! -f NOPARENTWAIT ] && [ "$(date -u +%H%M)" -lt 0245 ] && ps -axo command | /usr/bin/grep -E "bin/python (attack|train)\.py" | /usr/bin/grep -v theory-1204 | /usr/bin/grep -qv grep; do sleep 20; done
  swap=$(sysctl -n vm.swapusage | awk '{print $6}')
  echo "$(date -u +%FT%TZ) START $name free=${free}% swap_used=${swap}" >> runner.log
  case "$name" in
    select_*|gate_*|commit_*|hold_*) [ "${name#hold_yield}" != "$name" ] && { echo "$name" >> done.txt; continue; }; bash -c "$cmd" > "logs/$name.log" 2>&1;;
    *)
      # GPU job: inside our 45-min turn (slot.py holds the mutex) start it only if <= 20 min of the turn have passed (jobs <= 30 min, so a turn stays near 45 min)
      if [ -f SLOT_ACTIVE ] && [ $(( $(date +%s) - $(cut -d. -f1 SLOT_ACTIVE) )) -gt 1200 ]; then
        touch SLOT_DONE; while [ -f SLOT_ACTIVE ]; do sleep 5; done; sleep 180   # let the other room take its turn
      fi
      if [ ! -f SLOT_ACTIVE ]; then python3 detach.py logs/slot.out . /usr/bin/python3 slot.py > /dev/null; while [ ! -f SLOT_ACTIVE ]; do sleep 5; done; fi
      bash -c "$cmd" > "logs/$name.log" 2>&1;;
  esac
  rc=$?
  echo "$(date -u +%FT%TZ) END $name rc=$rc" >> runner.log
  if [ $rc -eq 0 ]; then echo "$name" >> done.txt
  elif [ "$(/usr/bin/grep -cxF "$name" retried.txt 2>/dev/null)" -lt 3 ]; then echo "$name" >> retried.txt; mv "logs/$name.log" "logs/$name.fail$(date +%s).log"; sleep 120
  else echo "$name" >> failed.txt; echo "$name" >> done.txt; fi
done
