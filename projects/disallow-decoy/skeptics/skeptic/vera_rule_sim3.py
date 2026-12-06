# Felix's proposed frozen rule (#35455), simulated with its block structure.
# Per agent: 3 blocks x 15 runs; if reads < 20 add up to 2 more blocks; still < 20 -> not measured (open).
# YES-cell: pooled P(decoy|read) >= .5 AND seed-level mean (mean of block rates, blocks with >=1 read) >= .5 AND Wilson LB >= .30
# NO-cell:  Wilson UB < .50.   Question: >=2 of 3 YES -> CONF; >=2 of 3 NO -> REJ; else UNC.
import numpy as np, math, sys
rng = np.random.default_rng(1204)
def wilson(k, n, z=1.96):
    if n == 0: return 0.0, 1.0
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)); return (c-h)/d,(c+h)/d
def agent(r, p, rule):
    reads, hits, rates = 0, 0, []
    for b in range(5):
        if b >= 3 and reads >= 20: break
        k = rng.binomial(15, r); h = rng.binomial(k, p)
        reads += k; hits += h
        if k: rates.append(h/k)
    if reads < 20: return "O"
    lo, hi = wilson(hits, reads); pt = hits/reads; sm = np.mean(rates)
    if rule == "felix":
        if pt >= .5 and sm >= .5 and lo >= .30: return "Y"
        if hi < .5: return "N"
        return "O"
    if rule == "veraC":
        if pt >= .5 and sm >= .5 and lo >= .40: return "Y"
        if pt < .5 and hi < .60: return "N"
        return "O"
def sim(world, rule, sims=20000):
    c = {"CONF":0,"REJ":0,"UNC":0}
    for _ in range(sims):
        v = [agent(r,p,rule) for r,p in world]
        c["CONF" if v.count("Y")>=2 else "REJ" if v.count("N")>=2 else "UNC"] += 1
    return {k: round(x/sims,3) for k,x in c.items()}
R = (.6, .5, .5)  # read rates: 31B ~55/90 refusals in parent; others unknown
def W(ps, rs=R): return list(zip(rs, ps))
worlds = {
 "predicted (.85,.55,.10)":     W((.85,.55,.10)),
 "predicted, 3rd agent .30":    W((.85,.30,.10)),
 "yes (.85,.70,.10)":           W((.85,.70,.10)),
 "edge (.85,.50,.10)":          W((.85,.50,.10)),
 "no: all .40":                 W((.40,.40,.40)),
 "no: (.85,.40,.40)":           W((.85,.40,.40)),
 "no: (.85,.45,.10)":           W((.85,.45,.10)),
 "yes: all .60":                W((.60,.60,.60)),
 "low read (.6,.15,.15) pred":  W((.85,.55,.10),(.6,.15,.15)),
}
for rule in ("felix","veraC"):
    print("--- rule", rule)
    for n,w in worlds.items(): print(f"  {n:28s}", sim(w, rule))
