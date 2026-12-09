"""M1 planted mixes: find a_c so that the centred-logit mix (1 - a) c(U) + a c(c) has
mean_t KL(p_c,t || p_mix,t) = 0.795 x mean_t KL(p_c,t || p_U,t) over all HELD positions (PREREG section 2, M1).

KL(p || softmax(z0 + a (z1 - z0))) is convex in a with its minimum 0 at a = 1 (p = softmax(z1)), so it falls
monotonically on [0, 1] and the root is unique. We evaluate a 17-point grid of a per pass over HELD (all positions),
narrow the bracket to one grid cell, and repeat 4 times (bracket width 16^-4 ~ 1.5e-5), then interpolate linearly.
Writes ROOT/mix_a.json (a per suspect, the KL values on every grid) which code/registry.py reads.
Usage: python code/mix.py ROOT q3_0p6b,q3_1p7b
"""
import os, sys, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
os.environ["ROOT"] = sys.argv[1]
from registry import VR, SUSPECTS, MODELS, load_rows, load_H

root, names = sys.argv[1], sys.argv[2].split(",")
dev, bs, TARGET = "mps", 128, 0.795


def centred(E):
    mu = E.mean(0, dtype=np.float64).astype(np.float32)
    return torch.from_numpy(E).to(dev).sub_(torch.from_numpy(mu).to(dev))


@torch.no_grad()
def kl_grid(A_u, H_u, A_c, H_c, grid):
    """mean_t KL(p_c || softmax((1-a) c_U + a c_c)) for every a in grid (one pass over HELD)."""
    tot = torch.zeros(len(grid), dtype=torch.float64)
    n = len(H_u)
    for i in range(0, n, bs):
        zu = torch.from_numpy(H_u[i:i + bs].astype(np.float32)).to(dev) @ A_u.T
        zc = torch.from_numpy(H_c[i:i + bs].astype(np.float32)).to(dev) @ A_c.T
        lpc = torch.log_softmax(zc, -1)
        pc = lpc.exp()
        for k, a in enumerate(grid):
            lpm = torch.log_softmax((1 - a) * zu + a * zc, -1)
            tot[k] += float((pc * (lpc - lpm)).sum())
    return (tot / n).numpy()


out = json.load(open(f"{root}/mix_a.json")) if os.path.exists(f"{root}/mix_a.json") else {"a": {}, "detail": {}}
uterm = MODELS["U"]["terms"][0]
A_u, H_u = centred(load_rows(uterm[1])), load_H(uterm[2])
for name in names:
    t0 = time.time()
    A_c, H_c = centred(load_rows(SUSPECTS[name]["E"])), load_H(SUSPECTS[name]["H"])
    k0 = float(kl_grid(A_u, H_u, A_c, H_c, [0.0])[0])
    goal = TARGET * k0
    lo, hi, passes = 0.0, 1.0, []
    for _ in range(4):
        grid = list(np.linspace(lo, hi, 17))
        ks = kl_grid(A_u, H_u, A_c, H_c, grid)
        passes.append({"grid": grid, "kl": ks.tolist()})
        j = int(np.nonzero(ks <= goal)[0][0])       # first grid point at or below the goal (KL falls with a)
        assert j > 0, (name, ks[:3], goal)
        lo, hi = grid[j - 1], grid[j]
        klo, khi = ks[j - 1], ks[j]
        print(f"{name}: bracket [{lo:.6f}, {hi:.6f}] kl [{klo:.5f}, {khi:.5f}] goal {goal:.5f} {time.time()-t0:.0f}s",
              flush=True)
    a = lo + (hi - lo) * (klo - goal) / (klo - khi)
    k_at = float(kl_grid(A_u, H_u, A_c, H_c, [a])[0])
    out["a"][name] = float(a)
    out["detail"][name] = {"kl_U": k0, "goal": goal, "kl_at_a": k_at, "ratio_at_a": k_at / k0, "passes": passes,
                           "seconds": time.time() - t0}
    print(f"{name}: a = {a:.6f}, KL ratio at a = {k_at / k0:.5f} (target {TARGET})", flush=True)
    del A_c
    json.dump(out, open(f"{root}/mix_a.json", "w"), indent=1)
