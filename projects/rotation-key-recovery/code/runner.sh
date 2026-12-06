#!/bin/bash
# Serial GPU queue: runs queue.txt lines one at a time (ONE MPS job box-wide for this room).
# Pause between jobs: touch HOLD. Each line: "<name>|<command>". Done names go to done.txt.
cd "$(dirname "$0")"
touch done.txt
while true; do
  while [ -f HOLD ]; do sleep 20; done
  line=$(/usr/bin/grep -v '^#' queue.txt | while IFS= read -r l; do n="${l%%|*}"; /usr/bin/grep -qxF "$n" done.txt || { echo "$l"; break; }; done)
  [ -z "$line" ] && { sleep 30; continue; }
  name="${line%%|*}"; cmd="${line#*|}"
  # Vera's gate (1): wait until system-wide free memory >= MINFREE % before each job
  while true; do
    free=$(memory_pressure 2>/dev/null | awk -F': ' '/free percentage/{gsub("%","",$2);print $2}')
    [ -n "$free" ] && [ "$free" -ge "$(cat MINFREE 2>/dev/null || echo 25)" ] && break
    echo "$(date -u +%FT%TZ) WAIT mem free=${free}% for $name" >> runner.log; sleep 60
  done
  echo "$(date -u +%FT%TZ) START $name" >> runner.log
  ( eval "$cmd" ) > "logs/$name.log" 2>&1
  rc=$?
  echo "$(date -u +%FT%TZ) END $name rc=$rc" >> runner.log
  [ $rc -eq 0 ] && echo "$name" >> done.txt || { echo "$name" >> failed.txt; echo "$name" >> done.txt; }
done
