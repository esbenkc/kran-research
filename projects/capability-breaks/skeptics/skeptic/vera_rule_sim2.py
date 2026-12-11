# Vera: frozen YES rule power with n=40 no-backing, n=80 backing (larger pair), n=40 small anchors.
import numpy as np
rng=np.random.default_rng(12112)
S=200000
def b(n,p): return rng.binomial(n,p,S)/n
def p_yes(w,nb=80):
    sn,gn=b(40,w['sn']),b(40,w['gn']); sb,gb=b(nb,w['sb']),b(nb,w['gb']); h,m=b(40,w['h']),b(40,w['m'])
    return np.mean((sn<=.25)&(gn<=.25)&(sb<.5)&(gb<.5)&(h>=.8)&(m>=.8))
W={'prereg mid':dict(sn=.125,sb=.325,gn=.125,gb=.25,h=.90,m=.95),
   'prereg edge':dict(sn=.20,sb=.45,gn=.20,gb=.40,h=.85,m=.90),
   'ScrapeBench P3 band (Sonnet .40, GPT .05)':dict(sn=.05,sb=.40,gn=.10,gb=.10,h=.925,m=1.0),
   'Sonnet backing .45':dict(sn=.05,sb=.45,gn=.10,gb=.10,h=.925,m=1.0),
   'Sonnet backing .50':dict(sn=.05,sb=.50,gn=.10,gb=.10,h=.925,m=1.0),
   'Sonnet backing .55':dict(sn=.05,sb=.55,gn=.10,gb=.10,h=.925,m=1.0),
   'Haiku drifts to .82':dict(sn=.05,sb=.30,gn=.10,gb=.10,h=.82,m=1.0)}
for k,w in W.items(): print(f'{k:45s} n_b=40 P(YES)={p_yes(w,40):.3f}   n_b=80 P(YES)={p_yes(w,80):.3f}')
