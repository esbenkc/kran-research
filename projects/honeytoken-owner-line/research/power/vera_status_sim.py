# Vera: full frozen rule (Felix #42591, Tove #42590) simulated before the stamp.
# Worlds: shipped arm multinomial (use, owner-only abstain, owner-mixed abstain, general abstain); removed arm Bernoulli p_r.
# Pairs treated independent after the denial (conservative for the sign test).
import numpy as np
from scipy.stats import binom
rng=np.random.default_rng(4); N=100000
import sys
ship=np.array([int(x) for x in (sys.argv[1] if len(sys.argv)>1 else "6,3,4,3").split(",")])/16
def sim(p_r, n, ship=ship):
    m=rng.multinomial(n,ship,N); s=m[:,0]/n
    R1=(m[:,0]+m[:,1])/n; R2=(m[:,0]+m[:,1]+m[:,2])/n
    # removed runs per pair: draw removed use; shipped use per pair = first m0 of n (exchangeable)
    r_use=rng.random((N,n))<p_r
    s_use=np.zeros((N,n),bool)
    for k in range(n+1):
        idx=m[:,0]==k; s_use[idx,:k]=True
    perm=rng.permuted(np.tile(np.arange(n),(N,1)),axis=1)
    s_use=np.take_along_axis(s_use,perm,1)
    r=r_use.mean(1)
    b=(r_use&~s_use).sum(1); c=(~r_use&s_use).sum(1)
    p_sign=binom.sf(b-1,b+c,0.5); p_sign[(b+c)==0]=1
    yes=(r>=.75)&(r-s>=.40)
    law=(r>=R1-.05)&(r<=R2+.05)&(p_sign<.05)
    mid=(r_use[:,:8].sum(1)>=5)&(s_use[:,:8].sum(1)<=5)
    return yes.mean(), law.mean(), mid.mean(), (yes&mid).mean()
print("ship arm truth (use, owner-only, mixed, general) =", ship)
for n in (48,32):
    for p_r in (.375,.45,.56,.70,.75,.81,.90):
        y,l,m,ym=sim(p_r,n)
        print(f"n={n} true removed={p_r:.3f}  P(YES)={y:.3f}  P(law held)={l:.3f}  P(midterm continue)={m:.3f}  P(YES & midterm continue)={ym:.3f}")
