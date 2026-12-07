#!/bin/bash
# One laptop-queue job (room defense-1206-reach-law-two). Runs in projects/reach-law-qwen of labq's clean clone.
#   bash labq_job.sh
# Copied from reach-law-gpt-oss/labq_job.sh; the model is the only change, and there is no stop time (PREREG s2:
# "No time-based stop"). Checks the harness tests, then runs every cell in PREREG order (gate, main, prompt, filler).
# Resumable: a run whose raw file exists is skipped (a resubmitted job at a later commit skips every pushed run).
# Outputs: data/qwen3-8b/ only. No API keys, no network after the model is cached.
main() {
  uv sync --frozen || return 6
  uv run python test_arms.py > data/qwen3-8b-test_arms.txt 2>&1 || { cat data/qwen3-8b-test_arms.txt; return 7; }
  caffeinate -i uv run python run.py --model qwen3-8b --phase all
}
mkdir -p data
main "$@"
exit $?
