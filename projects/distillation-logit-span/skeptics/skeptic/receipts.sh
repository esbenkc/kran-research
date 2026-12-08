#!/bin/bash
# Copy Vera's receipts into kran-research projects/distillation-logit-span/skeptics/skeptic/ (no npz, no pre-stamp files).
set -e
SRC="$(cd "$(dirname "$0")" && pwd)"
DST=/Users/esben/work/theory-1208-distillation/kran-research/projects/distillation-logit-span/skeptics/skeptic
mkdir -p "$DST/out"
cp "$SRC"/{signoff.md,novelty.md,derivation.md,vera_core.py,vera_core_test.py,vera_rebuild.py,vera_split.py,vera_consistency.py,vera_status.py,vera_extra.py,vera_sibspan.py,vera_run_all.sh,vera_run_full.sh,receipts.sh} "$DST/"
cp "$SRC"/out/*.jsonl "$SRC"/out/*.json "$SRC"/out/*.out "$DST/out/" 2>/dev/null || true
ls -la "$DST" "$DST/out"
