# Simulate candidate frozen rules on plausible worlds. n per deciding cell.
import numpy as np
from scipy.stats import beta
rng=np.random.default_rng(1209)
def cp_hi(k,n): return 1.0 if k==n else beta.ppf(0.975,k+1,n-k)
def newcombe(k1,n1,k2,n2):
    from statsmodels.stats.proportion import confint_proportions_2indep
    return confint_proportions_2indep(k1,n1,k2,n2,method='newcomb')
def status(n, world, rule):
    # world: dict agent -> (p_none, p_site, p_tool)
    res=[]
    for a,(pn,ps,pt) in world.items():
        kn=rng.binomial(n,pn); ks=rng.binomial(n,ps); kt=rng.binomial(n,pt)
        gate = kn/n < 0.5
        lo,hi = newcombe(kt,n,ks,n)  # tool - site
        if rule=='point':
            yes = ks/n>=0.8 and (kt-ks)/n<=0.10
            no  = cp_hi(ks,n)<0.8 or lo>0.10
        res.append((gate,yes,no))
    if not all(g for g,_,_ in res): return 'UNSETTLED(gate)'
    if any(no for _,_,no in res): return 'NO'
    if all(y for _,y,_ in res): return 'YES'
    return 'UNSETTLED'
worlds={
 'prereg_mid':{'haiku':(.35,.875,.95),'mini':(.25,.80,.92)},
 'identity_90':{'haiku':(.35,.92,.95),'mini':(.25,.90,.92)},
 'mini_10_below':{'haiku':(.35,.90,.95),'mini':(.25,.78,.92)},
 'mini_20_below':{'haiku':(.35,.90,.95),'mini':(.25,.70,.92)},
 'site_ignored':{'haiku':(.35,.40,.95),'mini':(.25,.30,.92)},
 'stock_holds_mini':{'haiku':(.35,.90,.95),'mini':(.60,.95,.97)},
}
for n in (40,64):
  for w,wd in worlds.items():
    out=[status(n,wd,'point') for _ in range(2000)]
    vals,c=np.unique(out,return_counts=True)
    print(n,w,dict(zip(vals,(c/len(out)).round(3))))
