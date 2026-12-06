#!/bin/bash
cd "$(dirname "$0")"
nice -n 5 .venv/bin/python vera_tail.py --bodies q4,emu --models base,stack_s0,stack_s1,stack_s2,penall_s0,penall_s1,shuf_s0,shuf_s1 --out vera_px_test.json > vera_px_test.log 2>&1
nice -n 5 .venv/bin/python vera_tail.py --split dev --bodies eager,q4 --models base,penall_s0,penall_s1,shuf_s0,shuf_s1,stack_s0,stack_s1,stack_s2 --out vera_px_dev.json > vera_px_dev.log 2>&1
echo DONE >> vera_px_dev.log
