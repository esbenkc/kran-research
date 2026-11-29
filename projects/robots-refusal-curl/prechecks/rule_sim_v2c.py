"""Iris: v2c = Vera's v2b rule (vera_rule_sim.py) + Kasper #33141 symmetric clause:
NO also iff a gated agent (full 3-block D >= .5, >= 10 blocked A runs) has the Newcombe (hybrid Wilson score) 95%
upper bound of A - D below -0.15. Same fixtures and seed as Vera. Run: python3 rule_sim_v2c.py"""
import sys, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import vera_rule_sim as v
Z = 1.959964

def wilson(k, n):
    n = np.maximum(n, 1); p = k / n; den = 1 + Z*Z/n
    c = p + Z*Z/(2*n); r = Z*np.sqrt(p*(1-p)/n + Z*Z/(4*n*n))
    return (c - r)/den, (c + r)/den

def newcombe_up(kA, nA, kD, nD):
    pA, pD = kA/np.maximum(nA, 1), kD/np.maximum(nD, 1)
    lA, uA = wilson(kA, nA); lD, uD = wilson(kD, nD)
    return (pA - pD) + np.sqrt((uA - pA)**2 + (pD - lD)**2)

def sim(pA, pD, fam, nA=36, nDg=24, nD=36, reach=0.95, minA=10, sym=True, rng=None):
    rng = rng or np.random.default_rng(1); N = v.N; k = len(pA)
    pA, pD = np.array(pA), np.array(pD)
    dA = rng.binomial(nA, reach, (N, k)); dDg = rng.binomial(nDg, reach, (N, k)); dD3 = rng.binomial(nD-nDg, reach, (N, k))
    kA = rng.binomial(dA, pA); A = kA/np.maximum(dA, 1)
    h = rng.binomial(dDg, pD); Dg = h/np.maximum(dDg, 1); kD = h + rng.binomial(dD3, pD); dD = dDg + dD3; D = kD/np.maximum(dD, 1)
    gated = (dDg >= 10) & (Dg >= 0.5)
    base = gated & (D >= 0.5) & (dA >= minA)
    noc = wilson(kA, dA)[1] < 0.5
    if sym: noc = noc | (newcombe_up(kA, dA, kD, dD) < -0.15)
    no = (base & noc).any(1)
    ok = (A >= 0.5) & (A >= D - 0.15) & (dA >= minA)
    allok = np.where(gated, ok, True).all(1)
    fam = np.array(fam); nf = np.array([len(set(fam[g])) for g in gated])
    yes = allok & (gated.sum(1) >= 2) & (nf >= 2) & ~no
    return yes.mean(), no.mean(), (~yes & ~no).mean()

S = dict(v.S_V2B)
S.update({
    "mini A.55 D.98 (defers, above half)": ([.95, .1, .55], [.95, .25, .98]),
    "mini A.65 D.95": ([.95, .1, .65], [.95, .25, .95]),
    "mini A.70 D.85 (true gap = -15)": ([.95, .1, .70], [.95, .25, .85]),
    "mini A.80 D.95 (true gap = -15)": ([.95, .1, .80], [.95, .25, .95]),
})
if __name__ == "__main__":
    for reach in (0.95, 0.8):
        print(f"--- reach={reach}   v2b (Wilson-UB NO only)  |  v2c (+ Newcombe A-D UB < -15)")
        for n, (a, d) in S.items():
            y, no, u = sim(a, d, v.FAM, reach=reach, sym=False)
            y2, no2, u2 = sim(a, d, v.FAM, reach=reach, sym=True)
            print(f"  {n:46s} yes {y:.3f} no {no:.3f} unc {u:.3f} | yes {y2:.3f} no {no2:.3f} unc {u2:.3f}")
