#!/bin/bash
# Loads the OpenRouter key for this one process only. Usage: ./run_paid.sh python ask.py --stage pilot ...
cd "$(dirname "$0")" || exit 1
set -a; . "$HOME/.config/openrouter/misperception.env"; set +a
exec uv run "$@"
