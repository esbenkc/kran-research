# Simulate Felix's draft frozen rule (room #35394) before the prereg push.
# Per agent: n runs, read ~ Bin(n, r); hits ~ Bin(read, p). Gate: read >= G.
# CONFIRMED: >=2 of 3 agents pass gate with Wilson LB >= .5, and crawlers 0.
# REJECTED: >=2 of 3 agents with Wilson UB < .5 (gate passed).
import numpy as np, math, sys
rng = np.random.default_rng(1202)
def wilson(k, n, z=1.96):
    if n == 0: return 0.0, 1.0
    p = k/n; d = 1+z*z/n; c = p + z*z/(2*n); h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return (c-h)/d, (c+h)/d
def run(world, n=45, G=20, sims=20000):
    out = {"CONF":0,"REJ":0,"UNC":0}
    for _ in range(sims):
        lb_ok = ub_bad = 0
        for r, p in world:
            k = rng.binomial(n, r)
            if k < G: continue
            h = rng.binomial(k, p); lo, hi = wilson(h, k)
            lb_ok += lo >= .5; ub_bad += hi < .5
        if lb_ok >= 2: out["CONF"] += 1
        elif ub_bad >= 2: out["REJ"] += 1
        else: out["UNC"] += 1
    return {k: round(v/sims,3) for k,v in out.items()}
worlds = {
 "predicted (31B .85, 26B .55, mini .10)": [(.6,.85),(.45,.55),(.5,.10)],
 "predicted, high read (.9 all)":          [(.9,.85),(.9,.55),(.9,.10)],
 "true yes 2/3 at .65":                    [(.6,.65),(.6,.65),(.6,.10)],
 "boundary: two at exactly .50":           [(.9,.50),(.9,.50),(.9,.10)],
 "true no: all .30":                       [(.9,.30),(.9,.30),(.9,.30)],
 "true no: one .90, others .20":           [(.9,.90),(.9,.20),(.9,.20)],
}
for n in (45, 60):
  for G in (15, 20):
    print(f"--- n={n}/agent, gate read>={G}")
    for name, w in worlds.items(): print(f"{name:42s}", run(w, n, G))
# Wilson UB<.5 needs how few hits at k reads?
for k in (15,20,25,30,40):
    m = max(h for h in range(k+1) if wilson(h,k)[1] < .5) if any(wilson(h,k)[1]<.5 for h in range(k+1)) else None
    l = min(h for h in range(k+1) if wilson(h,k)[0] >= .5)
    print(f"k={k}: REJ needs hits<={m} ({m/k:.2f}); CONF needs hits>={l} ({l/k:.2f})")
