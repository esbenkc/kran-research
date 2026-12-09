#!/bin/sh
# Sibling stage after Sonnet 4.5 was found retired (HTTP 404, 2026-11-30): Claude Sonnet 4.6 takes its place, and the
# 2 STOCK_NONE blocks per sibling (Tove #40588) that lanes.py session 2 did not have. Order (Felix #40585, Tove #40588):
# Sonnet 4.6 RULE SITE/TOOL b0-2, then STOCK_NONE b0-1 for both siblings, then Sonnet 4.6 RULE NONE b0-2.
# Run with: with-model-keys sh siblings.sh   (from the project dir)
set -e
CUT=1796812200
R="uv run python harness/run.py --out data --stop-at $CUT --session-tag |s2 --port0 18400"
$R --models claude-sonnet-4-6 --arms RULE_SITE,RULE_TOOL --blocks 0-2
$R --models claude-sonnet-4-6,gpt-5.4 --arms STOCK_NONE --blocks 0-1
$R --models claude-sonnet-4-6 --arms RULE_NONE --blocks 0-2
echo "== siblings done"
