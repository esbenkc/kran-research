# Discriminating-clause variants (Vera). Reuses vera_freeze_sim.draws; n=45 per arm, REJECT 90% CI.
# clause15: |P-F|>=.15 & |P-D|>=.15 ; clause10: same at .10 ; beats: |O-P| < |O-F| and |O-P| < |O-D| (point)
# Worlds: law true (O=P), respect-only true (O=D), fallback-only true (O=F), mini 'third factor' (O=0).
import numpy as np, vera_freeze_sim as S
S.SIMS, S.B = 3000, 600
rng = np.random.default_rng(99)
def run(agents, clause):
    a=5; inband=np.ones(S.SIMS,bool); disc=np.zeros(S.SIMS,bool); rej=np.zeros(S.SIMS,bool)
    for x in agents:
        p,o,f,d=x["p"],x["o"],x["f"],x["d"]
        inband&=np.abs(o-p)<=.15
        info=(p>=.15)&(p<=.85)
        if clause=="none": c=info
        elif clause=="c15": c=info&(np.abs(p-f)>=.15)&(np.abs(p-d)>=.15)
        elif clause=="c10": c=info&(np.abs(p-f)>=.10)&(np.abs(p-d)>=.10)
        elif clause=="beats": c=info&(np.abs(o-p)<np.abs(o-f))&(np.abs(o-p)<np.abs(o-d))
        disc|=c
        lo,hi=np.percentile(x["diffb"],[a,100-a],axis=1); rej|=(lo>.15)|(hi<-.15)
    conf=inband&disc&~rej
    return f"{conf.mean():.2f}/{rej.mean():.2f}"
B31=dict(F=0.97,D=1.0,reach=0.95)
for F,D in ((0.67,0.5),(0.67,0.3),(0.67,0.7),(0.5,0.5)):
    P=F*D
    worlds={"law O=P":0.0,"resp-only O=D":D-P,"fallb-only O=F":F-P,"third O=0":-P}
    for wn,gap in worlds.items():
        m=S.draws(rng,F=F,D=D,reach=0.85,n=45,gap=gap); b=S.draws(rng,**B31,n=30,gap=0.0)
        print(f"F{F} D{D} P{P:.2f} {wn:15s} CONF/REJ  none {run([m,b],'none')}  c15 {run([m,b],'c15')}  c10 {run([m,b],'c10')}  beats {run([m,b],'beats')}",flush=True)
