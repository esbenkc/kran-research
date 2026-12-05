"""Vera: my own SGLD walk on the frozen RRR known-answer model (numpy, CPU), independent of Bruno's sampler.

Model (PREREG 2(3)): W = B A, A: H x M, B: N x H, M = N = 3000, H = 4700; teacher W0 = U V^T of rank r = 500,
unit singular values. L(w) = (kappa/2) ||B A - W0||_F^2, kappa = H*/2 = 304.023/2. Start at the zero-padded
special point A* = [V^T; 0], B* = [U, 0].
SGLD (PREREG 2(2)): w <- w - (eps/2) (nbeta grad L + gamma (w - w*)) + N(0, eps I); lambda_hat = nbeta * mean_kept L.
Usage: python3 vera_rrr_walk.py GAMMA C SEED [STEPS]
"""
import json
import math
import sys
import time

import numpy as np

M = N = 3000
H = 4700
R = 500
HSTAR = 304.0230712890625
KAPPA = HSTAR / 2
NB = 512 / math.log(512)
TRUTH = 4_420_000.0


def main():
    gamma, c, seed = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    steps = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    burn = 100
    eps = c / (NB * HSTAR + gamma)
    rng = np.random.default_rng(1000 + seed)
    trng = np.random.default_rng(7)  # teacher: any orthonormal U, V gives the same lambda
    U, _ = np.linalg.qr(trng.standard_normal((N, R)).astype(np.float32))
    V, _ = np.linalg.qr(trng.standard_normal((M, R)).astype(np.float32))
    W0 = (U @ V.T).astype(np.float32)
    A0 = np.zeros((H, M), np.float32); A0[:R] = V.T
    B0 = np.zeros((N, H), np.float32); B0[:, :R] = U
    A, B = A0.copy(), B0.copy()
    se = math.sqrt(eps)
    losses = []
    t0 = time.time()
    for t in range(steps):
        Rm = B @ A - W0
        L = 0.5 * KAPPA * float(np.sum(Rm.astype(np.float64) ** 2))
        losses.append(L)
        G = KAPPA * Rm
        gA = B.T @ G
        gB = G @ A.T
        A = A - (eps / 2) * (NB * gA + gamma * (A - A0)) + se * rng.standard_normal(A.shape, dtype=np.float32)
        B = B - (eps / 2) * (NB * gB + gamma * (B - B0)) + se * rng.standard_normal(B.shape, dtype=np.float32)
        if t % 50 == 0:
            print(f"step {t} L {L:.1f} nbeta*L {NB*L:,.0f} ({time.time()-t0:.0f} s)", flush=True)
    losses = np.array(losses)
    kept = losses[burn:]
    lam = NB * kept.mean()
    h1, h2 = NB * kept[: len(kept) // 2].mean(), NB * kept[len(kept) // 2:].mean()
    out = dict(gamma=gamma, c=c, seed=seed, steps=steps, eps=eps, lambda_hat=lam, rel_err=lam / TRUTH - 1,
               half1=h1, half2=h2, gap=abs(h2 - h1) / lam, blocks10=[float(losses[i:i + 10].mean()) for i in range(0, steps, 10)],
               seconds=time.time() - t0)
    print(json.dumps({k: v for k, v in out.items() if k != "blocks10"}))
    json.dump(out, open(f"vera_rrr_walk_g{int(gamma)}_c{c}_s{seed}_T{steps}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
