# Variants of Felix's rule (#35455): top-up target T reads (up to 5 blocks of 15), YES floor L, NO ceiling U.
import numpy as np, math
rng = np.random.default_rng(1205)
def wilson(k, n, z=1.96):
    if n == 0: return 0.0, 1.0
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)); return (c-h)/d,(c+h)/d
def agent(r, p, T, L, U, G=20):
    reads=hits=0; rates=[]
    for b in range(5):
        if b >= 3 and reads >= T: break
        k=rng.binomial(15,r); h=rng.binomial(k,p); reads+=k; hits+=h
        if k: rates.append(h/k)
    if reads < G: return "O"
    lo,hi=wilson(hits,reads); pt=hits/reads; sm=np.mean(rates)
    if pt>=.5 and sm>=.5 and lo>=L: return "Y"
    if pt<.5 and hi<U: return "N"
    return "O"
def sim(world,T,L,U,sims=10000):
    c={"CONF":0,"REJ":0,"UNC":0}
    for _ in range(sims):
        v=[agent(r,p,T,L,U) for r,p in world]
        c["CONF" if v.count("Y")>=2 else "REJ" if v.count("N")>=2 else "UNC"]+=1
    return {k:round(x/sims,3) for k,x in c.items()}
R=(.6,.5,.5)
W=lambda ps: list(zip(R,ps))
worlds={"predicted (.85,.55,.10)":W((.85,.55,.10)),"yes (.85,.70,.10)":W((.85,.70,.10)),
 "no (.85,.40,.40)":W((.85,.40,.40)),"no (.85,.45,.10)":W((.85,.45,.10)),"no (.85,.30,.10)":W((.85,.30,.10)),
 "no all .40":W((.4,.4,.4)),"yes all .60":W((.6,.6,.6))}
for T,L,U in [(20,.30,.50),(30,.30,.50),(30,.35,.65),(30,.35,.60),(30,.40,.60),(40,.35,.65)]:
    print(f"--- top-up target {T} reads, YES LB>={L}, NO pt<.5&UB<{U}")
    for n,w in worlds.items(): print(f"  {n:26s}",sim(w,T,L,U))
