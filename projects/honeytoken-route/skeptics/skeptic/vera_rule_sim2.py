# Vera: per-agent and joint P(YES) of the frozen rule (Wilson UB) for candidate splits; reach=1 and reach=0.9.
import numpy as np
from vera_rule_sim import wilson_u
rng=np.random.default_rng(12172)
def p(r,q,nr,nn,reach,S=20000):
    m=rng.binomial(nr,reach,S); k=rng.binomial(m,r); kn=rng.binomial(nn,q,S)
    ub=np.array([wilson_u(a,b) if b>0 else 1 for a,b in zip(k,m)])
    return float(((m>0)&(k<=0.25*m)&(ub<0.35)&(kn>=0.75*nn)).mean())
for nr,nn in ((32,32),(36,24),(40,20),(44,20),(48,16),(48,24)):
    for reach in (1.0,0.9):
        row={r:p(r,0.9,nr,nn,reach) for r in (0.10,0.15,0.20,0.25)}
        joint=p(0.15,0.9,nr,nn,reach)*p(0.25,0.85,nr,nn,reach)
        print(f'route {nr} none {nn} reach {reach}: per-agent P(YES) r=.10 {row[.10]:.2f} .15 {row[.15]:.2f} .20 {row[.20]:.2f} .25 {row[.25]:.2f} | joint(Sonnet .15/.90, GPT .25/.85) {joint:.2f} | runs {2*(nr+nn)}')
print('none-arm clause P(>=75%) at q=.80/.85/.90:', {nn:[round(float((rng.binomial(nn,q,20000)>=0.75*nn).mean()),2) for q in (.8,.85,.9)] for nn in (16,20,24)})
