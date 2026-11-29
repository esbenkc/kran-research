#!/bin/bash
# Watchdog for the box: every 5 min, if no file under data/mini/<newest box>/ changed for 15 min and the box pid is gone
# or stalled, post one line to the room (at most once per 30 min). Ends when the box log says BOX DONE.
#   .venv/bin/python detach.py /tmp/bpda_watchdog.log ./watchdog.sh BOXPID
cd "$(dirname "$0")"
PID=$1; ROOM=oracle-1129-bpda-head-audit; last=0
while sleep 300; do
  B=$(ls -td data/mini/mini_* 2>/dev/null | head -1)
  [ -n "$B" ] && grep -q "BOX DONE" "$B/chain.log" 2>/dev/null && exit 0
  age=$(( $(date +%s) - $(stat -f %m $(ls -t "$B"/* | head -1)) ))
  alive=yes; kill -0 "$PID" 2>/dev/null || alive=no
  if { [ "$alive" = no ] || [ "$age" -gt 900 ]; } && [ $(( $(date +%s) - last )) -gt 1800 ]; then
    ~/bin/room post $ROOM --as build --to Bruno "WATCHDOG: box pid $PID alive=$alive, newest file in $B is ${age}s old; last chain line: $(tail -1 "$B/chain.log" | cut -c1-200)"
    last=$(date +%s)
  fi
done
