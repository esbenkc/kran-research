#!/bin/bash
# Serial GPU queue for this room: ONE job at a time (one MPS job of ours box-wide).
# queue.txt lines: "<name>|<command>". Picks the first undone job whose memory gate is met:
# free% (memory_pressure) >= MINFREE (file, default 25) for small jobs; >= 25 for d256/d512 jobs
# (Vera's gate, #36690/#36700). Pause between jobs: touch HOLD. One requeue after a failure.
cd "$(dirname "$0")"
touch done.txt
need_for() { case "$1" in *d256*|*d512*) echo 25;; *) cat MINFREE 2>/dev/null || echo 25;; esac; }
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
  swap=$(sysctl -n vm.swapusage | awk '{print $6}')
  echo "$(date -u +%FT%TZ) START $name free=${free}% swap_used=${swap}" >> runner.log
  ( eval "$cmd" ) > "logs/$name.log" 2>&1
  rc=$?
  echo "$(date -u +%FT%TZ) END $name rc=$rc" >> runner.log
  if [ $rc -eq 0 ]; then echo "$name" >> done.txt
  elif ! /usr/bin/grep -qxF "$name" retried.txt 2>/dev/null; then echo "$name" >> retried.txt; mv "logs/$name.log" "logs/$name.fail1.log"
  else echo "$name" >> failed.txt; echo "$name" >> done.txt; fi
done
