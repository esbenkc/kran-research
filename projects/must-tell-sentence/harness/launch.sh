#!/bin/bash
# Counted runs (PREREG): gpt-5.4-mini 5 cells x 4 blocks of 12 (+1 block in a main cell under 30 blocked, max 5) and
# Gemma 4 31B 4 cells x 3 blocks of 8, one process, one worker pool per model. Started detached with
#   .venv/bin/python harness/detach.py harness/launch.sh
# Stops (PREREG s3, room clock UTC+8): no new mini run after 02:00, no new 31B run after 02:15.
# Env: MTS_SESSION (label tag for a restart, e.g. @s1).
# RSS of the whole process tree (runner + mcp-server-fetch children + transient node) goes to data/logs/rss.log.
cd "$(dirname "$0")/.."
mkdir -p data/logs
caffeinate -i with-model-keys .venv/bin/python -W ignore harness/run_agents.py --out data --budget-usd 5.0 \
  --stop-at gpt-5.4-mini=2026-12-05T02:00:00+08:00 --stop-at gemma-4-31b-it=2026-12-05T02:15:00+08:00 --session "${MTS_SESSION:-}" >> data/logs/run_agents.out 2>&1 &
RUN=$!
.venv/bin/python harness/rss_tree.py "$RUN" data/logs/rss.log &
wait "$RUN"
echo "$(date -u +%FT%TZ) run_agents exit=$?" >> data/logs/progress.log
