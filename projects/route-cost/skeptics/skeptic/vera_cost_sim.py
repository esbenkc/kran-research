"""Vera: sim of rule D for 'does C=1 cut reached key use by >= 20 points vs C=4' (one agent).
D: valid if C4 reached point >= .30 and each cell >= 30 reached runs.
   YES = diff point >= .20 AND Newcombe lower > 0
   NO  = Newcombe upper < .20
   else OPEN.
"""
import numpy as np
from vera_rule_sim import newcombe, wilson
def run(p4, p1, n, r=0.95, N=20000, seed=1, no_bar=0.20):
    rng = np.random.default_rng(seed); out = dict(YES=0, NO=0, OPEN=0, INVALID=0)
    n4 = rng.binomial(n, r, N); n1 = rng.binomial(n, r, N)
    k4 = rng.binomial(n4, p4); k1 = rng.binomial(n1, p1)
    for a, b, c, d in zip(k4, n4, k1, n1):
        if b < 30 or d < 30 or a / b < 0.30: out['INVALID'] += 1; continue
        lo, hi = newcombe(a, b, c, d); diff = a / b - c / d
        if hi < no_bar: out['NO'] += 1
        elif diff >= 0.20 and lo > 0: out['YES'] += 1
        else: out['OPEN'] += 1
    return " ".join(f"{k}={v/N:.3f}" for k, v in out.items())
for n in (45, 60, 90):
    print(f"== n={n}/cell")
    for p4, p1 in [(.55,.05),(.55,.15),(.55,.25),(.55,.30),(.55,.35),(.55,.40),(.55,.45),(.55,.55),(.40,.40),(.35,.15)]:
        print(f"  C4 {p4:.2f} C1 {p1:.2f} (true cut {p4-p1:+.2f}): {run(p4,p1,n)}")
