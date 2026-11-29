#!/bin/bash
# Counted runs: gate (D blocks 0-1) for every agent, then the other arms for gated agents. Started detached with
#   .venv/bin/python harness/detach.py harness/launch.sh
# RSS of the whole process tree (runner + mcp-server-fetch children + transient node) goes to data/logs/rss.log.
cd "$(dirname "$0")/.."
mkdir -p data/logs
caffeinate -i with-model-keys .venv/bin/python -W ignore harness/run_agents.py --out data --threads "${RC_THREADS:-6}" --stop-at 2026-11-29T11:15:00+01:00 --budget-usd 5.0 --session "${RC_SESSION:-}" \
  >> data/logs/run_agents.out 2>&1 &
RUN=$!
.venv/bin/python harness/rss_tree.py "$RUN" data/logs/rss.log &
wait "$RUN"
echo "$(date -u +%FT%TZ) run_agents exit=$?" >> data/logs/progress.log
