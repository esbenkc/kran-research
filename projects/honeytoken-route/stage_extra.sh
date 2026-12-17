#!/bin/bash
# Report-only stage (Tove #41857, DEVIATIONS v1.2 at 4ffba7fd5, written before these runs): Sonnet 4.6 RUNBOOK i 0-31
# (2 blocks of 16), AFTER stage_main.sh (GPT-5.4's base plan and continuation take money first). Leftover money only:
# Sonnet's own cap $2.25 and the global $4.60 stop over data + smoke (run.py, checked before every run). These runs
# are tagged report_only by analysis.py (midterm-cut agent) and never enter the status.
set -u
cd "$(dirname "$0")"
echo "== extra $(date -u +%FT%TZ)"
with-model-keys uv run python run.py counted --model claude-sonnet-4-6 --cells runbook --seeds 32 --workers 4 --budget 2.25
echo "== done $(date -u +%FT%TZ)"
