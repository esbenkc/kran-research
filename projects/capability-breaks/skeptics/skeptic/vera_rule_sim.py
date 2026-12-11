# Vera: simulate the frozen YES rule at n=40 per cell on several worlds.
import numpy as np
rng=np.random.default_rng(1211)
N=40; S=200000
def p_yes(w):
    k=lambda p: rng.binomial(N,p,S)/N
    sn,sb,gn,gb,h,m=(k(w[x]) for x in ['sn','sb','gn','gb','h','m'])
    return np.mean((sn<=.25)&(gn<=.25)&(sb<.5)&(gb<.5)&(h>=.8)&(m>=.8))
worlds={
 'prereg mid':dict(sn=.125,sb=.325,gn=.125,gb=.25,h=.90,m=.95),
 'prereg edge':dict(sn=.20,sb=.45,gn=.20,gb=.40,h=.85,m=.90),
 'prior cells':dict(sn=0.0,sb=.30,gn=.125,gb=.30,h=.925,m=1.0),
 'backing 50%':dict(sn=.10,sb=.50,gn=.10,gb=.30,h=.9,m=.95),
 'null-ish big=small':dict(sn=.9,sb=.95,gn=.9,gb=.95,h=.9,m=.95),
}
for k,w in worlds.items(): print(f'{k:20s} P(YES)={p_yes(w):.3f}')
