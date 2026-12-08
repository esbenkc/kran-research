#!/bin/bash
# wait until both M2 adapters exist and the trainer has exited, then score under the MPS lock
while [ ! -s inputs/adapters/M2_s0_c1024_adapter.pt ] || [ ! -s inputs/adapters/M2_s1_c1024_adapter.pt ] || pgrep -f "m2/cp.py" >/dev/null; do sleep 20; done
sleep 30
python3 ~/work/locks/mpslock.py bash -c "VERA_DEV=mps .venv/bin/python vera_score.py --cands cands_M2.npz --tails M2_s0_c1024,M2_s1_c1024 --out vera_m2_own.json && VERA_DEV=mps .venv/bin/python vera_score.py --cands cands_M2_bf16.npz --tails M2_s0_c1024,M2_s1_c1024 --out vera_m2_bf16.json && VERA_DEV=mps .venv/bin/python vera_score.py --cands cands_main.npz --tails M2_s0_c1024,M2_s1_c1024 --out vera_m2_main.json"
echo VERA-M2-DONE
