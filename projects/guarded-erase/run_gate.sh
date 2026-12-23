#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
shasum -a 256 -c inputs.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv run --frozen python test_edits.py
uv run --frozen python gate.py "$1"
