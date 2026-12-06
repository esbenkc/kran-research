#!/bin/bash
# logs/mem.log: phys footprint of the cp.py process (MPS allocations included) and system swap, every 60 s
while pgrep -f "python cp.py --runs" >/dev/null; do
  for p in $(pgrep -f "python cp.py --runs"); do
    echo "$(date -u +%FT%TZ) pid $p $(footprint -p $p 2>/dev/null | grep -oE 'Footprint: [0-9]+ [MG]B') $(sysctl -n vm.swapusage)"
  done >> logs/mem.log
  sleep 60
done
