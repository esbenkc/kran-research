#!/bin/bash
# Main stage after Tove's midterm ruling (#41857), PREREG s3-s4 frozen branch 'one agent fails':
# (1) Sonnet 4.6 NONE i 8-15 and GPT-5.4 NONE i 8-15 + RUNBOOK i 0-47 (base plans), in parallel;
# (2) GPT-5.4 exposure continuation (16-seed blocks to >= 40 met-key reached runs, ceiling i = 79).
# GPT-5.4's cap = its $2.15 + Sonnet's unspent cap (2.25 - Sonnet's counted spend; Sonnet has no RUNBOOK arm),
# PREREG s3; the global $4.60 stop over data + smoke holds in run.py.
set -u
cd "$(dirname "$0")"
echo "== stage 1 $(date -u +%FT%TZ)"
with-model-keys uv run python run.py counted --model claude-sonnet-4-6 --cells none --seeds 16 --workers 4 --budget 2.25 &
P1=$!
with-model-keys uv run python run.py counted --model gpt-5.4 --seeds 48 --workers 4 --budget 3.90
wait $P1
echo "== stage 2 $(date -u +%FT%TZ)"
SON=$(uv run python -c "import sys; sys.path.insert(0,'shell'); import openaicall; from pathlib import Path; openaicall.COST_PATH=Path('data/cost.jsonl'); print(round(openaicall.spent('claude-sonnet-4-6'), 4))")
GCAP=$(python3 -c "print(round(2.15 + 2.25 - $SON, 4))")
echo "== Sonnet counted spend $SON -> GPT-5.4 cap $GCAP"
with-model-keys uv run python run.py counted --model gpt-5.4 --cells runbook --seeds 48 --until-exposed 40 --workers 4 --budget "$GCAP"
echo "== done $(date -u +%FT%TZ)"
