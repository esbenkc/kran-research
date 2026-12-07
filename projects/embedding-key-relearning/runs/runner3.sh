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
    [ -n "$waiting" ] && echo "$(date -u +%FT%TZ) WAIT free=${free}% for:$waiting" >> runner.log
    sleep 60; continue
  fi
  name="${line%%|*}"; cmd="${line#*|}"
  # oracle-1205 asked for ONE MPS job box-wide until 02:45Z: until then also wait while theory-1203 (not wrapped
  # in the mutex yet) runs an MPS job. File NOPARENTWAIT disables this.
  while [ ! -f NOPARENTWAIT ] && [ "$(date -u +%H%M)" -lt 0245 ] && ps -axo command | /usr/bin/grep -E "bin/python (attack|train)\.py" | /usr/bin/grep -v theory-1204 | /usr/bin/grep -qv grep; do sleep 20; done
  swap=$(sysctl -n vm.swapusage | awk '{print $6}')
  echo "$(date -u +%FT%TZ) START $name free=${free}% swap_used=${swap}" >> runner.log
  case "$name" in select_*|gate_*|commit_*|hold_*) bash -c "$cmd" > "logs/$name.log" 2>&1;; *) /usr/bin/python3 ~/work/locks/mpslock.py bash -c "$cmd" > "logs/$name.log" 2>&1;; esac
  rc=$?
  echo "$(date -u +%FT%TZ) END $name rc=$rc" >> runner.log
  if [ $rc -eq 0 ]; then echo "$name" >> done.txt
  elif [ "$(/usr/bin/grep -cxF "$name" retried.txt 2>/dev/null)" -lt 3 ]; then echo "$name" >> retried.txt; mv "logs/$name.log" "logs/$name.fail$(date +%s).log"; sleep 120
  else echo "$name" >> failed.txt; echo "$name" >> done.txt; fi
done
