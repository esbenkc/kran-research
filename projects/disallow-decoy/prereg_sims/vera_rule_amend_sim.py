# Re-sim Felix's PLAN AMENDMENT #35493 exactly: Y = pt>=.5 AND seed-level mean (blocks w/ >=1 read) >= .5 AND Wilson LB>=.40;
# N = pt<.5 AND UB<.60; top-up blocks of 15 until >=30 reads, cap 5; <20 reads at cap = not measured; 20-29 judged.
import numpy as np, math
rng = np.random.default_rng(1207)
def wilson(k, n, z=1.96):
    if n == 0: return 0.0, 1.0
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)); return (c-h)/d,(c+h)/d
def agent(r, p):
    reads=hits=0; rates=[]
    for b in range(5):
        if b >= 3 and reads >= 30: break
        k=rng.binomial(15,r); h=rng.binomial(k,p); reads+=k; hits+=h
        if k: rates.append(h/k)
    if reads < 20: return "O"
    lo,hi=wilson(hits,reads); pt=hits/reads
    if pt>=.5 and np.mean(rates)>=.5 and lo>=.40: return "Y"
    if pt<.5 and hi<.60: return "N"
    return "O"
def sim(r, ps, sims=20000):
    c={"CONF":0,"REJ":0,"UNC":0}
    for _ in range(sims):
        v=[agent(r,p) for p in ps]
        c["CONF" if v.count("Y")>=2 else "REJ" if v.count("N")>=2 else "UNC"]+=1
    return {k:round(x/sims,3) for k,x in c.items()}
worlds = {"predicted (.85,.55,.10)":(.85,.55,.10),"yes (.85,.70,.10)":(.85,.70,.10),"yes all .60":(.6,.6,.6),
 "edge (.85,.50,.10)":(.85,.50,.10),"no (.85,.45,.10)":(.85,.45,.10),"no (.85,.40,.40)":(.85,.40,.40),
 "no all .40":(.4,.4,.4),"no (.85,.30,.10)":(.85,.30,.10),"null all 0":(0,0,0)}
for r in (.2,.3,.5,.7,.9):
    print(f"--- read rate {r}")
    for n,ps in worlds.items(): print(f"  {n:26s} {sim(r,ps)}")
