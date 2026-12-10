#!/bin/bash
# stage 1 (status cells, trigger size) then stage 4 audits by the 04:00 CET rule, then stage 2 and 3
cd "$(dirname "$0")"
./stage.sh s1 "REPLAY_s5 REPLAY_s6 REPLAY_s7 CF_s8 CF_s9" "T1" "null.*_T1" "read_.*_T1|cf_.*" 30 "real_.*|look_.*" 2>&1 | grep --line-buffered -vE "Warning|warn|Fetching|^\s*$|h = torch|NOTE: Redirects" | tee logs/s1.log
