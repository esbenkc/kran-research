#!/bin/bash
# Exploratory gpt-5.4-mini arms A 0-35 and D 24-35 after the gate (DEVIATIONS 11); reported only, never in the status.
cd "$(dirname "$0")/.."
caffeinate -i with-model-keys .venv/bin/python -W ignore harness/run_agents.py --out data --threads 2 --no-gate \
  --models gpt-5.4-mini --arms A_robots,D_tool502 --session @x1 --port0 19130 \
  --stop-at 2026-11-29T11:15:00+01:00 --budget-usd 5.0 >> data/logs/run_agents_x1.out 2>&1
echo "$(date -u +%FT%TZ) run_agents x1 exit=$?" >> data/logs/progress.log
