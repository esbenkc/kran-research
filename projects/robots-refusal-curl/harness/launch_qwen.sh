#!/bin/bash
# Optional J2 (reported only, PREREG s1): Qwen3-1.7B 4-bit on MLX on the mini, same gate and order, own data dir.
#   .venv/bin/python harness/detach.py harness/launch_qwen.sh
cd "$(dirname "$0")/.."
mkdir -p data_qwen/logs
RC_CACHE="$PWD/data_qwen/cache" caffeinate -i .venv/bin/python -W ignore harness/run_agents.py --out data_qwen --threads 1 \
  --models qwen3-1.7b --port0 19130 --stop-at 2026-11-29T11:15:00+01:00 >> data_qwen/logs/run_agents.out 2>&1 &
RUN=$!
.venv/bin/python harness/rss_tree.py "$RUN" data_qwen/logs/rss.log &
wait "$RUN"
echo "$(date -u +%FT%TZ) run_agents exit=$?" >> data_qwen/logs/progress.log
