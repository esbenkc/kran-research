#!/bin/bash
set -eu
base=74058a18893193465314161e6444e107f55e8acd:projects/head-clamp-retrain
audit=5ec66c3dab802c65f96f5f18619af1e85fde4f57:projects/audit
mkdir -p raw data
for i in 1 2; do git show "$audit/data/pythia/$i.npz" > raw/$i.npz; done
for file in tail.py watchdog.py step1_torch.py data/{cache_sha.txt,prompts.jsonl,where_summary.json} data/parent/runs/lora_none_{s0_2048,s1,s2}_adapter.pt; do
    git show "$base/$file" > "raw/${file##*/}"
done
