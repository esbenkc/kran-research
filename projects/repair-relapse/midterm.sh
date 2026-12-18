#!/bin/bash
# J0 MIDTERM (PREREG 'Validity checks'): stack_s0 alone, repair to the stop rule (cap 512), then 32 resume updates;
# and the frozen read on the unrepaired stack_s0 adapter.
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
mkdir -p logs data/midterm
.venv/bin/python read.py --size 8b --files raw/adapters_in/stack_s0_lr0.0001_kl1_adapter.pt --out data/midterm/read_stack_s0_unrepaired.json 2>&1 | grep -v Warning | tee logs/midterm_read.log
.venv/bin/python rr.py --runs REP:0:32 --raw raw/midterm --out data/midterm/runs --repair-cap 512 2>&1 | grep -v "Warning\|W1217" | tee logs/midterm_rr.log
