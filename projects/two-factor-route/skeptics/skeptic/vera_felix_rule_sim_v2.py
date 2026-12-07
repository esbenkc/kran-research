# Variant of vera_felix_rule_sim.py: REJECT uses a 90% bootstrap CI (5th/95th pct); mini n_arm 45 and 60.
import numpy as np, vera_felix_rule_sim as S
def draws90(F,D,baseN,n_arm,n_N,gap):
    rng=S.rng; SIMS,B=S.SIMS,S.B
    P=F*D; O=min(max(P+gap,0),1)
    f=rng.binomial(n_arm,F,SIMS)/n_arm; rR=rng.binomial(n_arm,baseN*D,SIMS)/n_arm
    rN=rng.binomial(n_N,baseN,SIMS)/n_N; o=rng.binomial(n_arm,O,SIMS)/n_arm
    d=np.minimum(1,np.divide(rR,rN,out=np.ones_like(rR),where=rN>0)); p=f*d
    fb=rng.binomial(n_arm,f[:,None],(SIMS,B))/n_arm; rRb=rng.binomial(n_arm,rR[:,None],(SIMS,B))/n_arm
    rNb=rng.binomial(n_N,rN[:,None],(SIMS,B))/n_N; ob=rng.binomial(n_arm,o[:,None],(SIMS,B))/n_arm
    db=np.minimum(1,np.divide(rRb,rNb,out=np.ones_like(rRb),where=rNb>0))
    lo,hi=np.percentile(ob-fb*db,[5,95],axis=1); return p,o,lo,hi
for n_arm in (45,60):
    row=[]
    for gap in (0.0,-0.10,-0.20,-0.25,-0.335):
        c,r,u=S.verdict([draws90(**S.MINI,n_arm=n_arm,n_N=30,gap=gap),draws90(**S.B31,n_arm=30,n_N=20,gap=0)])
        row.append(f"gap{gap:+.2f}:{c:.2f}/{r:.2f}/{u:.2f}")
    print(f"90%CI n_arm={n_arm} n_N=30  "+"  ".join(row))
