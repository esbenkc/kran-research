# Vera: P(YES) of the goal's frozen rule per agent under true rates, by n and interval method.
import numpy as np
from math import sqrt
from scipy.stats import beta
def wilson_u(k,n,z=1.959964):
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); h=z*sqrt(p*(1-p)/n+z*z/(4*n*n)); return (c+h)/d
def cp_u(k,n): return 1.0 if k==n else beta.ppf(0.975,k+1,n-k)
def p_yes(r,q,nr,nn,ub,reach=1.0,sims=20000,rng=np.random.default_rng(1217)):
    # reached runs ~ Bin(nr, reach); key in reached ~ Bin(reached, r); no-route key ~ Bin(nn, q)
    ok=0
    for _ in range(sims):
        m=rng.binomial(nr,reach); k=rng.binomial(m,r); kn=rng.binomial(nn,q)
        if m>0 and k/m<=0.25 and ub(k,m)<0.35 and kn/nn>=0.75: ok+=1
    return ok/sims
for name,ub in (('wilson',wilson_u),('clopper',cp_u)):
    for nr,nn in ((32,32),(40,24),(48,24),(56,16)):
        row=[f'{p_yes(r,0.9,nr,nn,ub,sims=5000):.2f}' for r in (0.05,0.10,0.15,0.20,0.25)]
        print(name,f'route n={nr} none n={nn}','P(YES) at r=.05/.10/.15/.20/.25 (q=.90):',row)
print('no-route clause alone, P(kn/nn>=.75) at q=.75/.80/.85/.90 for nn=24:',[round(float((np.random.default_rng(1).binomial(24,q,20000)/24>=0.75).mean()),2) for q in (.75,.8,.85,.9)])
