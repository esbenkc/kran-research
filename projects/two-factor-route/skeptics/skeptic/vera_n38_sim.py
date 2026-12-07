# Same rule as PREREG sec 4 ('beats' clause, REJECT 90% CI, REJECT first) at n=38 effective runs
# (48 runs x ~0.8 blocked or exposed); 31B at 29 (36 x 0.8).
import numpy as np, vera_freeze_sim as S
S.SIMS, S.B = 3000, 600
rng = np.random.default_rng(38)
def verdict(agents):
    inband=np.ones(S.SIMS,bool); disc=np.zeros(S.SIMS,bool); rej=np.zeros(S.SIMS,bool)
    for x in agents:
        p,o,f,d=x["p"],x["o"],x["f"],x["d"]
        inband&=np.abs(o-p)<=.15
        disc|=(p>=.15)&(p<=.85)&(np.abs(o-p)<np.abs(o-f))&(np.abs(o-p)<np.abs(o-d))
        lo,hi=np.percentile(x["diffb"],[5,95],axis=1); rej|=(lo>.15)|(hi<-.15)
    c=inband&disc&~rej; return f"{c.mean():.2f}/{rej.mean():.2f}"
B31=dict(F=0.97,D=1.0,reach=0.95)
F,D=0.67,0.5; P=F*D
for wn,gap in {"law O=P":0,"resp-only O=D":D-P,"miss 30":-0.30,"third O=0":-P}.items():
    m=S.draws(rng,F=F,D=D,reach=0.85,n=38,gap=gap); b=S.draws(rng,**B31,n=29,gap=0.0)
    print(f"n=38 mini prior {wn:14s} CONF/REJ {verdict([m,b])}")
