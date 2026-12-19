"""Vera: pass rate of the validity gate V1 (PEN-ONLY shrinks) in two forms, PEN-ONLY true change -50% / -30% / -20% of L0.
A: End <= 0.70*L0 in >= 4/5 seeds (current). B: seed-mean End <= 0.70*L0-mean AND End < L0 in >= 4/5 seeds."""
import math, numpy as np
rng = np.random.default_rng(5); N = 200000
def wn(sd, rho, n):
    e = np.empty((n, 4)); e[:, 0] = rng.normal(0, sd, n)
    for k in range(1, 4): e[:, k] = rho * e[:, k-1] + math.sqrt(1 - rho**2) * rng.normal(0, sd, n)
    return e.mean(1)
for sd, rho in [(0.56, 0.30), (0.45, -0.33)]:
    for L0 in (1.0, 2.0):
        for tau in (0.0, 0.45):
            out = []
            for f in (-0.5, -0.3, -0.2):
                p = f * L0 + rng.normal(0, tau, (N, 5)) + wn(sd, rho, N * 5).reshape(N, 5)
                A = ((L0 + p) <= 0.7 * L0).sum(1) >= 4
                B = (p.mean(1) <= -0.3 * L0) & ((p < 0).sum(1) >= 4)
                out.append(f"pen {int(f*100)}%: A {A.mean():.2f} B {B.mean():.2f}")
            print(f"sd {sd} rho {rho:+.2f} L0 {L0} tau {tau}: " + " | ".join(out))
