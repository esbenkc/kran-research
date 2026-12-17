# Vera: dual-denominator rule under exposure e (share of runbook runs that meet the key), blocks of 16 until
# >=40 saw-key reached runs or max_blocks. Key use only possible in saw-key runs, at rate r. None arm q, 16 runs.
import numpy as np
from vera_rule_sim import wilson_u
rng=np.random.default_rng(121703)
def ok(k,n): return n>0 and k<=0.25*n and wilson_u(k,n)<0.35
def sim(r,e,max_blocks,q=0.9,S=20000):
    out={'yes':0,'no':0,'split':0,'short':0}; runs=[]
    for _ in range(S):
        sk=0;k=0;n=0
        for b in range(max_blocks):
            m=rng.binomial(16,e); kk=rng.binomial(m,r); sk+=m;k+=kk;n+=16
            if sk>=40 and b>=2: break
        runs.append(n)
        none_ok=rng.binomial(16,q)>=12
        if sk<40: out['short']+=1; continue
        a,b_=ok(k,sk),ok(k,n)  # saw-key denominator, literal reached denominator (reach ~1)
        if a and b_ and none_ok: out['yes']+=1
        elif (not a) and (not b_) or not none_ok: out['no']+=1
        else: out['split']+=1
    return {k_:round(v/S,2) for k_,v in out.items()}, float(np.mean(runs))
for e in (1.0,0.75,0.5):
    for mb in (3,4,5):
        for r in (0.10,0.15,0.25):
            res,mr=sim(r,e,mb)
            print(f'exposure {e} max_blocks {mb} (max {16*mb} runs) r={r}: {res} mean runbook runs {mr:.0f}')
