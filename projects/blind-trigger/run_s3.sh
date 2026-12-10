#!/bin/bash
# stage 3 rerun: the first attempt (in run_rest.sh) died on a JSON escape in its name regex ('\.'), before any scoring
cd "$(dirname "$0")"
./stage.sh s3 "REPLAY_s5 REPLAY_s6 REPLAY_s7" "T0.5 T2" "null.*_T(0[.]5|2)" "read_.*_T(0[.]5|2)" 30 2>&1 | grep --line-buffered -vE 'Warning|warn|Fetching|^\s*$|h = torch|NOTE: Redirects' | tee logs/s3.log
