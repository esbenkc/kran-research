#!/bin/bash
# chain.sh MIDTERM_RUNNER_PID: when the midterm runner exits with data/forecast.json written AND logs/GATE_MAIN_OK
# exists (touched after Vera's compute gate for job 3), start run_job.sh. Logs to logs/chain.log.
cd "$(dirname "$0")"
while kill -0 "$1" 2>/dev/null; do sleep 15; done
echo "$(TZ=Europe/Copenhagen date '+%H:%M:%S') midterm runner $1 exited; forecast.json $(test -f data/forecast.json && echo yes || echo NO)" >> logs/chain.log
test -f data/forecast.json || exit 1
while [ ! -f logs/GATE_MAIN_OK ]; do sleep 15; done
echo "$(TZ=Europe/Copenhagen date '+%H:%M:%S') gate ok, starting run_job.sh" >> logs/chain.log
bash run_job.sh
echo "$(TZ=Europe/Copenhagen date '+%H:%M:%S') run_job.sh exited" >> logs/chain.log
