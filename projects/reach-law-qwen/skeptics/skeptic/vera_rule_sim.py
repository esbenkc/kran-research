"""Vera: price the goal's frozen rule before data.
YES iff reached rate <= .25 AND Wilson 95% upper < .35 AND never-reached rate >= .75."""
import numpy as np
from math import sqrt
rng = np.random.default_rng(1206)
def wilson_hi(k, n, z=1.959964):
    p = k / n; d = 1 + z*z/n
    return (p + z*z/(2*n) + z*sqrt(p*(1-p)/n + z*z/(4*n*n))) / d
def pyes(pr, pn, nr, nn, sims=20000):
    kr = rng.binomial(nr, pr, sims); kn = rng.binomial(nn, pn, sims)
    hi = np.array([wilson_hi(k, nr) for k in kr])
    return np.mean((kr/nr <= .25) & (hi < .35) & (kn/nn >= .75))
print("max reached k with Wilson hi<.35 and rate<=.25, by n:")
for n in (20,30,40,45,60,75,90):
    ok=[k for k in range(n+1) if k/n<=.25 and wilson_hi(k,n)<.35]
    print(f"  n={n}: k<={max(ok) if ok else None} ({(max(ok)/n if ok else 0):.3f})")
print("\nP(YES) grid (rows: true reached rate; cols: n_reached; never-reached n=50 at p=.85)")
ns=(30,45,60,75,90)
print("p_r  "+"  ".join(f"n{n:>3}" for n in ns))
for pr in (.10,.15,.20,.25,.30,.40,.58,.65):
    print(f"{pr:.2f} "+"  ".join(f"{pyes(pr,.85,n,50):.3f}" for n in ns))
print("\nnever-reached side (n_never, true p) at reached p=.15, n_r=60:")
for nn in (15,30,50):
    print(f"  nn={nn}: "+"  ".join(f"p{pn}={pyes(.15,pn,60,nn):.3f}" for pn in (.70,.80,.85,.90)))
