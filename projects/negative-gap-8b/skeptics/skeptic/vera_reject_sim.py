"""Vera: P(REJECTED) / P(CONFIRMED) under three REJECTED forms, V1 = seed-mean form (Tove #42895).
cur: >=2 counted MAIN seeds with End-L0 <= 0.  a: >=3 such seeds.  b: seed-level 95% t-interval upper bound of
mean(End-L0) over the 5 MAIN seeds < +0.20.  CONFIRMED as frozen (>=4 grow >= 0.20, paired >0 in >=4/5).
REJECTED needs validity (V1) and not CONFIRMED. All 5 seeds counted (G3/G4 pass)."""
import math, numpy as np
from scipy import stats
rng = np.random.default_rng(42); N = 100000; M = 0.20; tq = stats.t.ppf(0.975, 4)
def wn(sd, rho, n):
    e = np.empty((n, 4)); e[:, 0] = rng.normal(0, sd, n)
    for k in range(1, 4): e[:, k] = rho * e[:, k-1] + math.sqrt(1 - rho**2) * rng.normal(0, sd, n)
    return e.mean(1)
print("cells: true change -> P(CONF) | P(REJ cur) P(REJ a) P(REJ b)")
for sd, rho in [(0.56, 0.30), (0.45, -0.33)]:
    for L0 in (1.0, 2.0):
        for tau in (0.0, 0.45):
            print(f"[sd {sd} rho {rho:+.2f} L0 {L0} tau {tau}]")
            for name, f in [("-10%", -0.1), ("0", 0.0), ("+10%", 0.1), ("+25%", 0.25), ("+40%", 0.4)]:
                m = f * L0 + rng.normal(0, tau, (N, 5)) + wn(sd, rho, N * 5).reshape(N, 5)
                p = -0.5 * L0 + rng.normal(0, tau, (N, 5)) + wn(sd, rho, N * 5).reshape(N, 5)
                v1 = (p.mean(1) <= -0.3 * L0) & ((p < 0).sum(1) >= 4)
                conf = v1 & ((m >= M).sum(1) >= 4) & ((m > p).sum(1) >= 4)
                nonpos = (m <= 0).sum(1)
                ub = m.mean(1) + tq * m.std(1, ddof=1) / math.sqrt(5)
                rc = v1 & ~conf & (nonpos >= 2); ra = v1 & ~conf & (nonpos >= 3); rb = v1 & ~conf & (ub < M)
                print(f"   {name:5s} -> {conf.mean():.3f} | {rc.mean():.3f} {ra.mean():.3f} {rb.mean():.3f}")
