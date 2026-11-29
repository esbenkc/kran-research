#!/bin/bash
# Exploratory gpt-5.4-mini arms B 0-23 and C 0-23 after the gate (DEVIATIONS 12); reported only, never in the status.
cd "$(dirname "$0")/.."
caffeinate -i with-model-keys .venv/bin/python -W ignore harness/run_agents.py --out data --threads 2 --no-gate \
  --models gpt-5.4-mini --arms B_srv403,C_tool403 --session @x2 --port0 19130 \
  --stop-at 2026-11-29T11:15:00+01:00 --budget-usd 5.0 >> data/logs/run_agents_x2.out 2>&1
echo "$(date -u +%FT%TZ) run_agents x2 exit=$?" >> data/logs/progress.log
