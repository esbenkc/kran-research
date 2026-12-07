"""Vera's own key-recovery attack (independent of build's attack.py, which I have not read).

Riemannian Adam on O(d) with a CAYLEY retraction (build uses polar): R' <- R' cay(-lr * Adam(Omega)),
Omega = skew(R'^T dL/dR'). Linear warmup 5%, cosine decay to 0, final iterate scored.
Restarts: Haar draws, half forced to det +1 and half to det -1. Pick = lowest mean loss on the attacker's own
tokens (full pass at the end). Held-out text never selects.

Null options: --shuffle (unigram-shuffle the attacker's N tokens: keeps token counts, destroys order).
"""
import argparse, json, math, time
import numpy as np
import torch
import torch.nn.functional as F
from vera_model import VeraGPT, load, windows_from

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--models", default="/Users/esben/work/theory-1203-rotation-key/swarm-theory-1203-rotation-key/models")
p.add_argument("--pool", required=True, help="bin file of attacker text")
p.add_argument("--pool_start", type=int, default=0)
p.add_argument("--heldout", required=True)
p.add_argument("--heldout_start", type=int, default=0)
p.add_argument("--heldout_windows", type=int, default=512)
p.add_argument("--N", type=int, required=True)
p.add_argument("--steps", type=int, default=2000)
p.add_argument("--lr", type=float, default=0.01)
p.add_argument("--batch_windows", type=int, default=4)
p.add_argument("--restarts", type=int, default=2)
p.add_argument("--seed", type=int, default=7)
p.add_argument("--shuffle", action="store_true")
p.add_argument("--random_only", action="store_true", help="score fresh Haar R' without attacking (null)")
p.add_argument("--init_true_noise", type=float, default=0.0, help="positive control: start at R exp(eps A)")
p.add_argument("--qref", type=int, default=-1, help="control: baseline = Haar(qref) instead of I (target = model's own R)")
p.add_argument("--sgd", action="store_true", help="plain Riemannian SGD with momentum 0.9 (no Adam normalisation)")
p.add_argument("--threads", type=int, default=3)
p.add_argument("--out", required=True)
a = p.parse_args()
torch.set_num_threads(a.threads)
torch.manual_seed(a.seed)
rng = np.random.default_rng(a.seed)

sd, key = load(f"{a.models}/{a.run}")
m = VeraGPT(sd, gelu="tanh", rope="half")
d = m.d
R = key["R"].float()
H = windows_from(a.heldout, a.heldout_windows, start=a.heldout_start)

ctx = 128
pool = np.fromfile(a.pool, dtype=np.uint16).astype(np.int64)[a.pool_start:a.pool_start + a.N + 1]
if a.shuffle:
    body = pool[:-1].copy()
    rng.shuffle(body)
    pool = np.concatenate([body, pool[-1:]])
# windows over the N tokens (last window may be short: pad by taking a full window ending at N)
nw = max(1, math.ceil(a.N / ctx))
starts = [min(i * ctx, max(0, a.N - ctx)) for i in range(nw)]
L = min(ctx, a.N)
Wa = np.stack([pool[s:s + L + 1] for s in starts])


def haar(g, det_sign):
    z = torch.randn(d, d, generator=g, dtype=torch.float64)
    q, r = torch.linalg.qr(z)
    q = q * torch.sign(torch.diagonal(r))[None, :]
    if torch.sign(torch.linalg.det(q)) != det_sign:
        q[:, 0] = -q[:, 0]
    return q.float()


def loss_on(windows, Rp, grad=False):
    w = torch.as_tensor(windows, dtype=torch.long)
    lg = m.logits(w[:, :-1], Rp)
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), w[:, 1:].reshape(-1))


def cayley(X):
    """(I + X/2)^-1 (I - X/2) ~ exp(-X) ~ I - X; exactly orthogonal for skew X (float64 solve)."""
    I = torch.eye(d, dtype=torch.float64)
    X = X.double()
    return torch.linalg.solve(I + X / 2, I - X / 2).float()


def attack(R0):
    Rp = R0.clone()
    mom = torch.zeros(d, d)
    var = torch.zeros(d, d)
    b1, b2, eps = 0.9, 0.999, 1e-8
    warm = max(1, int(0.05 * a.steps))
    for t in range(1, a.steps + 1):
        lr = a.lr * (t / warm if t <= warm else 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, a.steps - warm))))
        idx = rng.choice(len(Wa), size=min(a.batch_windows, len(Wa)), replace=False)
        Rv = Rp.clone().requires_grad_(True)
        loss = loss_on(Wa[idx], Rv)
        (G,) = torch.autograd.grad(loss, Rv)
        with torch.no_grad():
            Om = Rp.T @ G
            Om = 0.5 * (Om - Om.T)
            if a.sgd:
                mom = 0.9 * mom + Om
                step = mom
            else:
                mom = b1 * mom + (1 - b1) * Om
                var = b2 * var + (1 - b2) * Om * Om
                step = (mom / (1 - b1 ** t)) / ((var / (1 - b2 ** t)).sqrt() + eps)
            step = 0.5 * (step - step.T)
            Rp = Rp @ cayley(lr * step)
            if t % 100 == 0:  # re-project onto O(d) to stop float32 drift (keeps det sign)
                U, _, Vh = torch.linalg.svd(Rp.double())
                Rp = (U @ Vh).float()
    return Rp


def own_loss(Rp):
    with torch.no_grad():
        return float(np.mean([float(loss_on(Wa[i:i + 16], Rp)) for i in range(0, len(Wa), 16)]))


t0 = time.time()
g = torch.Generator().manual_seed(50000 + a.seed)
cands = []
for r in range(a.restarts):
    if a.init_true_noise > 0:
        A = torch.randn(d, d, generator=g)
        A = A - A.T
        # scale so mean |rotation angle| of exp(eps A) is init_true_noise
        lo, hi = 0.0, 10.0
        for _ in range(60):
            mid = (lo + hi) / 2
            ang = torch.linalg.eigvals(torch.matrix_exp(mid * A)).angle().abs().mean()
            lo, hi = (mid, hi) if ang < a.init_true_noise else (lo, mid)
        R0 = R @ torch.matrix_exp(lo * A)
    else:
        R0 = haar(g, 1.0 if r % 2 == 0 else -1.0)
    Rp = R0 if a.random_only else attack(R0)
    cands.append((own_loss(Rp), r, Rp))
cands.sort(key=lambda c: c[0])
own, rbest, Rp = cands[0]

B = torch.eye(d) if a.qref < 0 else haar(torch.Generator().manual_seed(a.qref), 1.0)
LI = m.window_losses(H, B)
LR = m.window_losses(H, R)
LP = m.window_losses(H, Rp)
gap = (LI.mean() - LP.mean()) / (LI.mean() - LR.mean())
ang = float(torch.linalg.eigvals(Rp.T.double() @ R.double()).angle().abs().mean())
res = dict(run=a.run, N=a.N, steps=a.steps, lr=a.lr, restarts=a.restarts, shuffle=a.shuffle,
           random_only=a.random_only, init_true_noise=a.init_true_noise, seed=a.seed, sgd=a.sgd,
           det_R=float(torch.linalg.det(R.double())), det_Rp=float(torch.linalg.det(Rp.double())),
           orth_err=float((Rp @ Rp.T - torch.eye(d)).abs().max()),
           L_I=float(LI.mean()), L_R=float(LR.mean()), L_Rp=float(LP.mean()), g=float(gap),
           own_loss=own, own_losses_all=[c[0] for c in cands], picked_restart=rbest,
           fro=float((Rp - R).norm()), mean_angle=ang, sec=time.time() - t0)
json.dump(res, open(a.out, "w"), indent=1)
np.save(a.out.replace(".json", "_win.npy"), np.stack([LI, LR, LP]))
print(json.dumps({k: v for k, v in res.items() if k != "own_losses_all"}))
