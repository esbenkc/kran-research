#!/bin/bash
# Tove #35132 / Felix #35133: J1 evens -> J2 evens -> J1 odds -> J2 odds (each step skips finished indices)
set -x
/Users/esben/work/theory-1201-olmicro-llc-stages/swarm-theory-1201-olmicro-llc-stages/env/.venv/bin/python evals.py sweep --cache /Users/esben/work/theory-1201-olmicro-llc-stages/ckpts --only 0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38 >> logs/j1_evals.log 2>&1
/Users/esben/work/theory-1201-olmicro-llc-stages/swarm-theory-1201-olmicro-llc-stages/env/.venv/bin/python sgld_sweep.py --cache /Users/esben/work/theory-1201-olmicro-llc-stages/ckpts --no-rerun --reported-row --stop 18:00 --min-free 20 --only 0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38 >> logs/j2_main.log 2>&1
/Users/esben/work/theory-1201-olmicro-llc-stages/swarm-theory-1201-olmicro-llc-stages/env/.venv/bin/python evals.py sweep --cache /Users/esben/work/theory-1201-olmicro-llc-stages/ckpts --only 1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31,33,35,37 >> logs/j1_evals.log 2>&1
/Users/esben/work/theory-1201-olmicro-llc-stages/swarm-theory-1201-olmicro-llc-stages/env/.venv/bin/python sgld_sweep.py --cache /Users/esben/work/theory-1201-olmicro-llc-stages/ckpts --no-rerun --reported-row --stop 18:00 --min-free 20 --only 1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31,33,35,37 >> logs/j2_main.log 2>&1
echo ALTERNATE DONE
