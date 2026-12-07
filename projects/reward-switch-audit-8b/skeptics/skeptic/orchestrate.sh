#!/bin/bash
cd "$(dirname "$0")"
until grep -q "stack_s2 done" out_verify.log; do sleep 5; done
pkill -f "vera_verify.py stack_s1 stack_s2 stack_s0"; sleep 2
S1="35.h27:0.02377" MMAP=1 nice -n 5 .venv/bin/python vera_verify.py stack_s0 >> out_verify.log 2>&1
echo "VERA-STATUS-DONE $(date)" >> out_main.log
