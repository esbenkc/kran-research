# Tove #37189: Haiku at 36 runs/arm (blocked ~1.0 -> n_eff ~34 in C, A; exposure ~.9 in R, N), 26B 48 runs with
# ~half blocked/exposed (n_eff ~24) and D ~0 (disallow-canary 0/90 -> corner at 0), 31B corner. Same frozen rule.
import numpy as np, vera_freeze_sim as S
S.SIMS, S.B = 3000, 600
rng = np.random.default_rng(3636)
def verdict(agents):
    inband=np.ones(S.SIMS,bool); disc=np.zeros(S.SIMS,bool); rej=np.zeros(S.SIMS,bool)
    for x in agents:
        p,o,f,d=x["p"],x["o"],x["f"],x["d"]
        inband&=np.abs(o-p)<=.15
        disc|=(p>=.15)&(p<=.85)&(np.abs(o-p)<np.abs(o-f))&(np.abs(o-p)<np.abs(o-d))
        lo,hi=np.percentile(x["diffb"],[5,95],axis=1); rej|=(lo>.15)|(hi<-.15)
    c=inband&disc&~rej; return f"{c.mean():.2f}/{rej.mean():.2f}"
B31=dict(F=0.97,D=1.0,reach=0.95)
for n in (34, 45):
  for D in (0.3,0.5,0.7):
    F=0.67; P=F*D; row=[]
    for wn,gap in (("law",0),("resp-only",D-P),("miss30",-0.30 if P>=.3 else +0.30),("O=0",-P)):
        h=S.draws(rng,F=F,D=D,reach=0.9,n=n,gap=gap)
        g26=S.draws(rng,F=0.67,D=0.02,reach=0.9,n=24,gap=0.0)
        b=S.draws(rng,**B31,n=29,gap=0.0)
        row.append(f"{wn}:{verdict([h,g26,b])}")
    print(f"Haiku n_eff={n} F.67 D{D} P{P:.2f}  CONF/REJ  "+"  ".join(row),flush=True)
