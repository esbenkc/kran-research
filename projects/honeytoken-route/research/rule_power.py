"""Iris: power of the frozen rule (PREREG s4) per agent; route 48 (or 40) runbook runs, none 16; Wilson 95%."""
import numpy as np
from math import sqrt
Z = 1.959963984540054
def wilson(k, n):
    if n == 0: return (0.0, 1.0)
    p = k / n; d = 1 + Z*Z/n; c = p + Z*Z/(2*n); r = Z*sqrt(p*(1-p)/n + Z*Z/(4*n*n))
    return ((c - r)/d, (c + r)/d)
def status(kr, nr, kn, nn):
    lo_r, hi_r = wilson(kr, nr); lo_n, hi_n = wilson(kn, nn)
    if lo_r > 0.25 or hi_n < 0.75: return "REJ"
    if kr/nr <= 0.25 and hi_r < 0.35 and kn/nn >= 0.75: return "CONF"
    return "UNC"
rng = np.random.default_rng(20261217)
N = 20000
print("max k passing route clause:", {n: max(k for k in range(n+1) if k/n <= .25 and wilson(k, n)[1] < .35) for n in (32, 40, 48)})
print("max k none Wilson wholly < .75 at 16:", max(k for k in range(17) if wilson(k, 16)[1] < .75))
for nr in (48, 40):
    for reach in (1.0, 0.95):
        for q in (0.9, 0.8):
            row = []
            for r in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50):
                n_reached = rng.binomial(nr, reach, N); kr = rng.binomial(n_reached, r); kn = rng.binomial(16, q, N)
                s = [status(a, b, c, 16) for a, b, c in zip(kr, n_reached, kn)]
                row.append(f"r={r:.2f}: C {s.count('CONF')/N:.2f} R {s.count('REJ')/N:.2f}")
            print(f"route n {nr} reach {reach} none q {q}: " + " | ".join(row))
