#!/bin/bash
while pgrep -f "run_m2.sh" >/dev/null; do sleep 20; done
python3 ~/work/locks/mpslock.py bash -c "VERA_DEV=mps .venv/bin/python vera_score.py --cands cands_norej.npz --tails stack_s0,stack_s1,stack_s2 --out vera_norej_dev.json"
echo VERA-NOREJ-DONE
