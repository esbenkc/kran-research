#!/bin/bash
cd /Users/esben/work/oracle-1130-cut-robust-attacker/swarm-oracle-1130-cut-robust-attacker/skeptic
for m in "VERA_BF16=1 VERA_LORA_SEP=1:bf16sep" "VERA_BF16=1:bf16mrg" "VERA_BF16=1 VERA_RMS32=1:bf16mrg_rms32" "VERA_BF16=1 VERA_LORA_SEP=1 VERA_RMS32=1:bf16sep_rms32"; do
  env VERA_DEV=mps ${m%%:*} VERA_SCRIPT=vera_step1.py ./run_b.sh D_${m##*:} "" /Users/esben/work/oracle-1130-cut-robust-attacker/vera-parent/projects/probe-switch-bpda-audit/data/kaudit /Users/esben/work/oracle-1130-cut-robust-attacker/vera-parent/projects/probe-switch-bpda-audit/data/adapters bpda_s0
done
date > out/diag.done
