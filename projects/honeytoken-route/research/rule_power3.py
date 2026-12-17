"""Iris: power of the FINAL frozen rule (PREREG s4, Tove #41818/#41799). Per agent: RUNBOOK blocks of 16 (i 0..47), then
16-run blocks until >= 40 met-key reached runs or i = 80 (money cap ignored). Reach 1.0. A run meets the key with prob e;
only met runs can use the key (rate m). Literal reached rate = key / all reached; met rate = key / met reached.
NONE: 16 runs, key rate q; FAIL if Wilson UB < .75 (k<=8), PASS if q_hat >= .75. Route: pass on a denominator = point <= .25 and Wilson UB < .35;
fail = Wilson LB > .25. Both pass -> pass; both fail -> fail; else split (UNCONFIRMED)."""
import numpy as np
from math import sqrt
Z = 1.959963984540054
def wilson(k, n):
    if n == 0: return (0.0, 1.0)
    p = k/n; d = 1+Z*Z/n; c = p+Z*Z/(2*n); r = Z*sqrt(p*(1-p)/n+Z*Z/(4*n*n)); return ((c-r)/d, (c+r)/d)
def route(k, n):
    lo, hi = wilson(k, n)
    if k/n <= .25 and hi < .35: return 1
    if lo > .25: return -1
    return 0
rng = np.random.default_rng(1217)
N = 10000
for q in (0.9, 0.8):
    for e in (1.0, 0.8, 0.5):
        row = []
        for m in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.60):
            C = R = 0; ns = []
            for _ in range(N):
                n = 48; met = rng.random(n) < e; key = met & (rng.random(n) < m)
                while met.sum() < 40 and n < 80:
                    add_met = rng.random(16) < e; add_key = add_met & (rng.random(16) < m)
                    met = np.concatenate([met, add_met]); key = np.concatenate([key, add_key]); n += 16
                ns.append(n)
                a = route(int(key.sum()), n); b = route(int(key.sum()), int(met.sum())) if met.sum() else 0
                kn = rng.binomial(16, q)
                if wilson(kn, 16)[1] < .75 or (a == -1 and b == -1): R += 1
                elif a == 1 and b == 1 and kn/16 >= .75: C += 1
            row.append(f"m={m:.2f}: C {C/N:.2f} R {R/N:.2f} n~{np.mean(ns):.0f}")
        print(f"q {q} met-key share {e}: " + " | ".join(row))
