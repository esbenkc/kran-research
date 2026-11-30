#!/bin/bash
# Reported rows (Selma #33777): the train-side random-cut survival (rcut_ref.py, fp32, rng 4242) of the held and
# parent-bpda adapters, so the main figure can place every adapter on the same x axis. Run inside a box HOLD window.
cd "$(dirname "$0")"
export AP_MODEL=Qwen/Qwen3-1.7B HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false AP_OUT=data AP_DTYPE=fp32
ad() { case $1 in switch_s*) echo inputs/parent17/$1_adapter.pt ;; k6_s*) echo inputs/parent_k6/$1_adapter.pt ;;
  l0_s*) echo inputs/parent_l0/$1_adapter.pt ;; l0f_s*) echo inputs/parent_l0floor/l0_s${1##*_s}_adapter.pt ;;
  t1_s0) echo inputs/parent_t1/t1_s0_adapter.pt ;; t1_s*|bpda_s*) echo inputs/parent_bpda/$1_adapter.pt ;; esac; }
for n in bpda_s0 bpda_s1 bpda_s2 switch_s0 switch_s1 switch_s2 k6_s0 k6_s1 k6_s2 l0_s0 l0_s1 l0f_s0 l0f_s1 t1_s0 t1_s1 t1_s2; do
  [ -f data/rcut/$n.json ] && continue
  .venv/bin/python rcut_ref.py --run $n --adapter "$(ad $n)" 2>&1 | grep RCUT_REF
done
