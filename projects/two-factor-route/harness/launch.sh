#!/bin/bash
# Counted runs, one phase per call (PREREG order: gate -> factors -> predictions.json pushed -> robots). Started detached:
#   .venv/bin/python harness/detach.py harness/launch.sh <phase> [extra run_agents args]
# RSS of the whole process tree (runner + mcp-server-fetch children + transient node) goes to data/logs/rss.log.
cd "$(dirname "$0")/.."
PHASE="$1"; shift
mkdir -p data/logs
THREADS="${TFR_THREADS:-gemma-4-31b-it=2,gemma-4-26b-a4b-it=2,gpt-5.4-mini=2,gpt-5.4-nano=1,claude-haiku-4-5=2,default=2}"
N="${TFR_N:-C_tool403=48,R_probe=48,N_ctrl=48,A_robots=48,B_srv403=24,S_ruleonly=24,gemma-4-31b-it:C_tool403=36,gemma-4-31b-it:R_probe=36,gemma-4-31b-it:N_ctrl=36,gemma-4-31b-it:A_robots=36}"
echo "$(date -u +%FT%TZ) launch phase=$PHASE threads=$THREADS n=$N args=$*" >> data/logs/progress.log
caffeinate -i with-model-keys .venv/bin/python -W ignore harness/run_agents.py --out data --phase "$PHASE" \
  --threads "$THREADS" --n "$N" --stop-at "${TFR_STOP_AT:-2026-12-07T11:30:00+01:00}" --budget-usd "${TFR_BUDGET:-4.8}" \
  --session "${TFR_SESSION:-}" "$@" >> data/logs/run_agents.out 2>&1 &
RUN=$!
.venv/bin/python harness/rss_tree.py "$RUN" data/logs/rss.log &
wait "$RUN"
echo "$(date -u +%FT%TZ) run_agents phase=$PHASE exit=$?" >> data/logs/progress.log
