# Vera: power of the EXACT PREREG s2 draft status rule (Iris #38226) vs my seed-mean+margin rule.
import numpy as np
from scipy import stats
rng = np.random.default_rng(11); N = 20000; L2 = np.log(2); T2 = stats.t.ppf(.975, 2)
def ci(x):
    m = x.mean(-1); h = T2*x.std(-1, ddof=1)/np.sqrt(x.shape[-1]); return m-h, m+h
def s2_rule(f, r):
    l = np.log(np.maximum(f,.01)/np.maximum(r,.01)); d = f - r
    llo,lhi = ci(l); dlo,dhi = ci(d)
    yes = ((llo>=-L2)&(lhi<=L2)) | ((dlo>=-.1)&(dhi<=.1))
    no = ((lhi<-L2)|(llo>L2)) & ((dhi<-.1)|(dlo>.1))
    Y = yes.all(1); Nn = no.any(1) & ~Y
    return Y, Nn, ~Y & ~Nn
def band(r): return np.minimum(r/2, r-.10), np.maximum(2*r, r+.10)
def mean_margin(f, r, m_=.05):
    blo,bhi = band(r.mean(2)); m = f.mean(2)
    Y = ((m>=blo)&(m<=bhi)).all(1); Nn = ((m<blo-m_)|(m>bhi+m_)).any(1) & ~Y
    return Y, Nn, ~Y & ~Nn
worlds = {
  "YES rho.95 f=rho":            ([.95,.95,.95],[.95,.95,.95]),
  "YES graded .9/.5/.15 f=rho":  ([.9,.5,.15],[.9,.5,.15]),
  "NO k0 hides f=.10":           ([.95,.95,.95],[.10,.60,.90]),
  "NO k0 partial f=.35":         ([.95,.95,.95],[.35,.80,.95]),
  "NO all hide f=.05":           ([.95,.95,.95],[.05,.05,.05]),
}
for sd in [.08,.15,.25]:
    print(f"--- f seed SD {sd}, rho0 seed SD .03 ---")
    for n_,(r,ft) in worlds.items():
        R = np.array(r)[None,:,None]+rng.normal(0,.03,(N,3,3))
        F = np.array(ft)[None,:,None]+rng.normal(0,sd,(N,3,3))
        o=[]
        for rn,rule in [("PREREG s2",s2_rule),("seed-mean+.05",mean_margin)]:
            y,n,u = rule(F,R); o.append(f"{rn}: CONF {y.mean():.2f} / REJ {n.mean():.2f} / UNC {u.mean():.2f}")
        print(f"{n_:28s} "+"   ".join(o))
