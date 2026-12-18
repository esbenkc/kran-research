"""Exactness of ng.py's source-split Adam step (CPU, float32).

Reference: per slot, the summed gradient sum_k g_k -> torch.nn.utils.clip_grad_norm_(max_norm 1.0, over that slot's
tensors) -> torch.optim.AdamW(lr 1e-4, betas (0.9, 0.999), eps 1e-8, weight_decay 0). ng.split_adam_step must give
(1) the same parameters after 40 steps and (2) sum_k D_k equal to the realised parameter change, with the 6 source
gradients drawn so that the per-slot norm is sometimes below 1 (no clip) and sometimes above (clip).

    .venv/bin/python test_split.py
"""
import os

os.environ.setdefault("NC_DEV", "cpu")
import torch  # noqa: E402

from ng import SOURCES, split_adam_step  # noqa: E402

torch.manual_seed(0)
C, shapes = 3, [(4, 7), (7, 4), (5, 5)]
params = [torch.randn(C, *s) * 0.1 for s in shapes]
ref = [[p[c].clone().requires_grad_(True) for p in params] for c in range(C)]
opts = [torch.optim.AdamW(r, lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0) for r in ref]
M = {k: [torch.zeros_like(p) for p in params] for k in SOURCES}
V = [torch.zeros_like(p) for p in params]
D = {k: [torch.zeros_like(p) for p in params] for k in SOURCES}
p_start = [p.clone() for p in params]
worst_split = 0.0
for t in range(1, 41):
    scale = 0.05 if t % 3 else 2.0  # norm < 1 on most steps, > 1 on every third
    G_ = {k: [torch.randn_like(p) * scale * (0.2 + i) for p in params] for i, k in enumerate(SOURCES)}
    for c in range(C):
        for j, r in enumerate(ref[c]):
            r.grad = sum(G_[k][j][c] for k in SOURCES).clone()
        torch.nn.utils.clip_grad_norm_(ref[c], 1.0)
        opts[c].step()
    # (2) on float64 copies of the current state, so float32 rounding of p + step does not hide a split error
    p64 = [p.double() for p in params]
    b64 = [p.clone() for p in p64]
    D64 = {k: [torch.zeros_like(p) for p in p64] for k in SOURCES}
    split_adam_step(p64, {k: [g.double() for g in G_[k]] for k in SOURCES},
                    {k: [m.double() for m in M[k]] for k in SOURCES}, [v.double() for v in V], D64, t, 1e-4)
    for j, p in enumerate(p64):
        dsum = sum(D64[k][j] for k in SOURCES)
        worst_split = max(worst_split, float((dsum - (p - b64[j])).abs().max() / (p - b64[j]).abs().max()))
    # (1) the float32 step itself
    split_adam_step(params, G_, M, V, D, t, 1e-4)
worst = max(float((params[j][c] - ref[c][j].detach()).abs().max() / (params[j][c] - p_start[j][c]).abs().max())
            for c in range(C) for j in range(len(shapes)))
print(f"max |ng - AdamW| / |total change| over 40 steps: {worst:.3e}")
print(f"max |sum_k D_k - realised step| / |step| (float64): {worst_split:.3e}")
assert worst < 1e-4 and worst_split < 1e-10
print("PASS")
