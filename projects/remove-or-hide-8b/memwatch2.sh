#!/bin/bash
# memwatch2.sh PATTERN LOG [KILL_FOOTPRINT_MB] [MIN_FREE_PCT] [KILL_RSS_MB] [LOW_SAMPLES]: every 10 s log RSS, phys footprint and system free% of
# the newest pid matching ^PATTERN; kill it when footprint > limit, RSS > limit, or system free% < min at LOW_SAMPLES
# samples in a row (10 s apart).
pat="$1"; log="$2"; lim="${3:-5000}"; minfree="${4:-15}"; rlim="${5:-5000}"; nlow="${6:-2}"; low=0
while true; do
  p=$(pgrep -n -f "^$pat")
  if [ -n "$p" ]; then
    rss=$(ps -o rss= -p $p | awk '{print int($1/1024)}')
    fp=$(footprint $p 2>/dev/null | awk '/Footprint:/{for(i=1;i<=NF;i++) if($i=="Footprint:") {v=$(i+1); u=$(i+2); if(u=="GB") v=v*1024; if(u=="KB") v=v/1024; print int(v); exit}}')
    fr=$(sysctl -n kern.memorystatus_level)
    echo "$(TZ=Europe/Copenhagen date '+%H:%M:%S') pid $p rss ${rss}MB footprint ${fp}MB free ${fr}%" >> "$log"
    if [ "$fr" -lt "$minfree" ]; then low=$((low+1)); else low=0; fi
    if { [ -n "$fp" ] && [ "$fp" -gt "$lim" ]; } || { [ -n "$rss" ] && [ "$rss" -gt "$rlim" ]; } || [ "$low" -ge "$nlow" ]; then
      echo "KILL rss $rss (limit $rlim) footprint $fp (limit $lim) free $fr (min $minfree, low $low)" >> "$log"; kill $p; low=0
    fi
  fi
  sleep 10
done
