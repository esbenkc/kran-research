# T2: simulate the FINAL frozen rule (Felix #35471) at final sizes.
# Per agent: 3 blocks x 15 runs; if reads < 30 after block 3, top up to 2 more blocks of 15 (scripted).
# < 30 reads at cap -> open. Y: pt >= .50 AND Wilson LB >= .40. N: pt < .50 AND Wilson UB < .60. else open.
# CONFIRMED: >= 2 of 3 Y (crawlers 0 assumed). REJECTED: >= 2 of 3 N. else UNCONFIRMED.
import numpy as np, math
rng = np.random.default_rng(1206)
def wilson(k, n, z=1.96):
    if n == 0: return 0.0, 1.0
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)); return (c-h)/d,(c+h)/d
def agent(r, p):
    reads=hits=0
    for b in range(5):
        if b >= 3 and reads >= 30: break
        k=rng.binomial(15,r); reads+=k; hits+=rng.binomial(k,p)
    if reads < 30: return "O", reads
    lo,hi=wilson(hits,reads); pt=hits/reads
    if pt>=.5 and lo>=.40: return "Y", reads
    if pt<.5 and hi<.60: return "N", reads
    return "O", reads
def sim(r, ps, sims=20000):
    c={"CONF":0,"REJ":0,"UNC":0}; nr=[]
    for _ in range(sims):
        v=[]
        for p in ps:
            a,k=agent(r,p); v.append(a); nr.append(k)
        c["CONF" if v.count("Y")>=2 else "REJ" if v.count("N")>=2 else "UNC"]+=1
    return {k:round(x/sims,3) for k,x in c.items()}, np.mean(nr)
worlds = {
 "predicted (.85,.55,.10)": (.85,.55,.10), "yes (.85,.70,.10)": (.85,.70,.10), "yes all .60": (.6,.6,.6),
 "edge (.85,.50,.10)": (.85,.50,.10),
 "no (.85,.45,.10)": (.85,.45,.10), "no (.85,.40,.40)": (.85,.40,.40), "no all .40": (.4,.4,.4),
 "no (.85,.30,.10)": (.85,.30,.10), "null all 0": (0,0,0),
}
for r in (.3,.5,.7,.9):
    print(f"--- read rate {r} for every agent")
    for n,ps in worlds.items():
        res, mr = sim(r, ps); print(f"  {n:26s} {res}  mean reads/agent {mr:.0f}")
