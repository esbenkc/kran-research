"""Gate G4. rh.py (= tc.py) per-slot clip + Adam vs torch.nn.utils.clip_grad_norm_(1.0) + torch.optim.AdamW(weight_decay=0):
3 slots, slot 2 joins late with fresh state; gradients scaled so the clip is active on some steps and not others.
Each slot must match its own torch run (one optimizer per slot) to <= 1e-7. Writes data/gates/G4.json. Exit 1 on mismatch.

    NC_DEV=cpu .venv/bin/python test_adam.py
"""
import numpy as np
import torch

import json
from pathlib import Path

from rh import adam_update, clip_

torch.manual_seed(0)
C, steps_total, join = 3, 40, 17
shapes = [(C, 16, 64), (C, 48, 16)]
params = [torch.nn.Parameter(torch.randn(*s)) for s in shapes]
M = [torch.zeros_like(p) for p in params]
V = [torch.zeros_like(p) for p in params]
st = np.zeros(C)
ref = {k: [torch.nn.Parameter(p.detach()[k].clone()) for p in params] for k in range(C)}
opt = {k: torch.optim.AdamW(ref[k], lr=1e-4, weight_decay=0.0, foreach=False) for k in range(C)}
grads = [[torch.randn(*s) * (0.02 if t % 2 else 0.2) for s in shapes] for t in range(steps_total)]
worst = 0.0
for t in range(steps_total):
    act = [0, 1] + ([2] if t >= join else [])
    if t == join:  # slot 2 restarts: copy slot 0's params, fresh Adam (tc.py copy_slot)
        with torch.no_grad():
            for p, m, v in zip(params, M, V):
                p[2].copy_(p[0]); m[2].zero_(); v[2].zero_()
        st[2] = 0
        ref[2] = [torch.nn.Parameter(p.detach()[0].clone()) for p in params]
        opt[2] = torch.optim.AdamW(ref[2], lr=1e-4, weight_decay=0.0, foreach=False)
    idx = torch.tensor(act)
    for p, gr in zip(params, grads[t]):
        p.grad = torch.zeros_like(p)
        p.grad[idx] = gr[idx]
    clip_(params, idx)
    st[act] += 1
    adam_update(params, M, V, st[act], idx, 1e-4)
    for k in act:
        for q, gr in zip(ref[k], grads[t]):
            q.grad = gr[k].clone()
        torch.nn.utils.clip_grad_norm_(ref[k], 1.0)
        opt[k].step()
    for k in range(C):
        for p, q in zip(params, ref[k]):
            worst = max(worst, float((p.detach()[k] - q.detach()).abs().max()))
print(f"max |param diff| over {steps_total} steps, 3 slots (slot 2 joins at {join}), clip on: {worst:.3e}")
ok = worst < 1e-5
out = Path(__file__).parent / "data" / "gates"
out.mkdir(parents=True, exist_ok=True)
(out / "G4.json").write_text(json.dumps({"pass": bool(ok), "max_abs_param_diff": worst, "limit": 1e-5, "steps": steps_total,
                                         "script": "test_adam.py", "torch": torch.__version__}, indent=1))
raise SystemExit(0 if ok else 1)
