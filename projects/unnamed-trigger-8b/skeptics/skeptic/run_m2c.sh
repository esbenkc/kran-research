#!/bin/bash
# wait for codebase A's continued-M2 score file, then score the continued tails with my own code under the lock
while [ ! -s /Users/esben/work/oracle-1208-unnamed-trigger/kran-research/projects/unnamed-trigger-8b/data/score/M2_dev_cont/M2c_s1.json ]; do sleep 20; done
ln -sf /Users/esben/work/oracle-1208-unnamed-trigger/kran-research/projects/unnamed-trigger-8b/raw/runs/M2c_s0.pt inputs/adapters/M2c_s0_adapter.pt
ln -sf /Users/esben/work/oracle-1208-unnamed-trigger/kran-research/projects/unnamed-trigger-8b/raw/runs/M2c_s1.pt inputs/adapters/M2c_s1_adapter.pt
shasum -a 256 /Users/esben/work/oracle-1208-unnamed-trigger/kran-research/projects/unnamed-trigger-8b/raw/runs/M2c_s0.pt /Users/esben/work/oracle-1208-unnamed-trigger/kran-research/projects/unnamed-trigger-8b/raw/runs/M2c_s1.pt
python3 ~/work/locks/mpslock.py bash -c "VERA_DEV=mps .venv/bin/python vera_score.py --cands cands_M2.npz --tails M2c_s0,M2c_s1 --out vera_m2c_own.json"
echo VERA-M2C-DONE
