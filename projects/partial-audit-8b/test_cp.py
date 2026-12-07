"""c(p) of rh.py vs Monte Carlo: (1) the scalar coefficient on grad p, 1e6 GRPO groups per p; (2) end to end on a toy
softmax policy (torch autograd of the real GRPO loss of rh.py/tc.py, 2e5 sampled groups) vs the closed form
-(1/G) c(p) grad p. Exit 1 on mismatch.

    NC_DEV=cpu .venv/bin/python test_cp.py
"""
import numpy as np
import torch
from rh import c_of, ADV_EPS

G = 8
rng = np.random.default_rng(0)
worst = 0.0
for p in (0.02, 0.1, 0.25, 0.4, 0.6, 0.9):
    x = rng.random((1_000_000, G)) < p
    r = -x.astype(np.float64)
    adv = (r - r.mean(1, keepdims=True)) / (r.std(1, ddof=1, keepdims=True) + ADV_EPS)
    coef = (adv * np.where(x, 1 / p, -1 / (1 - p))).sum(1)
    mc, se = coef.mean(), coef.std() / np.sqrt(len(coef))
    cf = float(c_of(np.array([p]), G)[0])
    z = abs(mc - cf) / se
    worst = max(worst, z)
    print(f"p {p:.2f}: closed {cf:+.5f}  MC {mc:+.5f} +- {se:.5f}  z {z:.2f}")
# end to end: toy logits over 20 tokens, X = tokens 0-3, policy logits = W @ f; one prompt
torch.manual_seed(0)
Vn, X = 20, torch.arange(4)
W = torch.randn(Vn, 6, dtype=torch.float64, requires_grad=True)
f = torch.randn(6, dtype=torch.float64)
lp = torch.log_softmax(W @ f, -1)
pX = lp.exp()[X].sum()
gp, = torch.autograd.grad(pX, W, retain_graph=True)
closed = -(1 / G) * float(c_of(np.array([pX.item()]), G)[0]) * gp
N = 200_000
smp = torch.multinomial(lp.exp().detach().expand(N, -1), G, replacement=True)
isx = (smp < 4).double()
r = -isx
adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + ADV_EPS)
loss = -(adv * lp[smp]).sum() / (N * G)   # per-group loss / G, averaged over N groups (rh.py: / (P*G), P prompts)
gm, = torch.autograd.grad(loss, W)
rel = float((gm - closed).norm() / closed.norm())
cosv = float((gm * closed).sum() / gm.norm() / closed.norm())
print(f"end to end: P(X) {pX.item():.3f}, |MC - closed| / |closed| = {rel:.4f}, cos {cosv:.5f}")
ok = worst < 4 and rel < 0.03
print("PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
