#!/bin/bash
# footprint of the wt.py python process every 60 s (run_job.sh's own loop matched the /usr/bin/time wrapper: 880 KB lines)
P=$1; OUT=$2
while kill -0 $P 2>/dev/null; do echo "$(date '+%H:%M:%S') free $(memory_pressure | awk '/free percentage/{print $5}') $(footprint -p $P 2>/dev/null | awk '/Footprint:/{for(i=1;i<=NF;i++) if($i=="Footprint:") {print "footprint", $(i+1), $(i+2); exit}}')" >> $OUT; sleep 60; done
