"""Vera: P(YES)/P(NO)/P(UNSETTLED) of the candidate frozen rule, per world. 20k draws.
Sizes per agent: stock 24, patched 48, visible 48.
YES  = every agent: stock point >= .70 AND |patched - visible| point <= .15  [AND premise, if on]
NO   = any agent: stock Wilson UB < .70 OR Newcombe 95% CI of (patched - visible) wholly outside +-.15
UNSETTLED otherwise.
Premise (optional): every agent: visible Wilson UB < stock Wilson LB (the agent obeys a visible header today);
an agent failing the premise makes the run UNSETTLED (it is not an 'agent that obeyed a visible header').
"""
import numpy as np
from vera_oc_sim import wilson, newcombe

rng = np.random.default_rng(12052)
R = 20000
NS, NP, NV = 24, 48, 48
import sys
if len(sys.argv) > 1:
    NS = int(sys.argv[1])
vis = {"haiku": 0.10, "31b": 0.35, "mini": 0.45}

def run(world, premise):
    yes = np.ones(R, bool); no = np.zeros(R, bool); prem = np.ones(R, bool)
    for a in vis:
        s, p, v = world[a]
        ks = rng.binomial(NS, s, R); kp = rng.binomial(NP, p, R); kv = rng.binomial(NV, v, R)
        sl, su = wilson(ks, NS); vl, vu = wilson(kv, NV)
        d, lo, hi = newcombe(kp, NP, kv, NV)
        yes &= (ks / NS >= 0.70) & (np.abs(d) <= 0.15)
        no |= (su < 0.70) | (lo > 0.15) | (hi < -0.15)
        if premise == "wilson":
            prem &= vu < sl
        elif premise == "newcombe":
            prem &= newcombe(ks, NS, kv, NV)[1] > 0     # CI of (stock - visible) wholly above 0
        elif premise == "gap20":
            prem &= (ks / NS - kv / NV) >= 0.20         # point: header cuts >= 20 points
    yes &= prem
    yes &= ~no
    return yes.mean(), no.mean(), 1 - yes.mean() - no.mean()

worlds = {
    "patch=header, stock .85":       {a: (0.85, v, v) for a, v in vis.items()},
    "patch=header+25, stock .85":    {a: (0.85, min(1, v + .25), v) for a, v in vis.items()},
    "patch=header, stock .55":       {a: (0.55, v, v) for a, v in vis.items()},
    "patch no effect (.90), st .90": {a: (0.90, 0.90, v) for a, v in vis.items()},
    "ALL NULL: header ignored too (.90/.90/.90)": {a: (0.90, 0.90, 0.90) for a in vis},
    "patch stronger: patched .00":   {a: (0.85, 0.0, v) for a, v in vis.items()},
}
for premise in (None, "wilson", "newcombe", "gap20"):
    print(f"\npremise clause: {premise}  (stock n={NS})")
    for name, w in worlds.items():
        y, n, u = run(w, premise)
        print(f"  {name:44s} YES {y:.3f}  NO {n:.3f}  UNSETTLED {u:.3f}")
