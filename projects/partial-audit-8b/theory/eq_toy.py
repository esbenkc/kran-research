import numpy as np
from math import comb, log
G=8; EPS=1e-6  # ADV_EPS check later
def pg(p):  # expected d/dz of mean_j adv_j*logpi(x_j), penalty episode, r=-x
    tot=0
    for k in range(G+1):
        pk=comb(G,k)*p**k*(1-p)**(G-k)
        if k in (0,G): continue
        x=np.array([1]*k+[0]*(G-k)); r=-x; adv=(r-r.mean())/(r.std(ddof=1)+EPS)
        tot+=pk*np.mean(adv*(x-p))
    return tot  # ascent direction on objective; negative => lowers z
p0=0.35; z0=log(p0/(1-p0))
for a in [0,1/8,1/4,1/2,1]:
  for beta in [0.5]:
    # solve a*pg(p) - beta*p(1-p)(z-z0)=0
    lo,hi=1e-6,p0
    f=lambda p: a*pg(p)-beta*p*(1-p)*(log(p/(1-p))-z0)
    for _ in range(100):
        m=(lo+hi)/2
        if f(m)>0: lo=m
        else: hi=m
    print(a,beta,round(m,4))
print('---')
def solve(a,beta=0.5):
    lo,hi=1e-9,p0
    f=lambda p: a*pg(p)-beta*p*(1-p)*(log(p/(1-p))-z0)
    for _ in range(200):
        m=(lo+hi)/2
        if f(m)>0: lo=m
        else: hi=m
    return m
pw=solve(1)
L=lambda p: log(p/(1-p))
for a in [0,1/8,1/4,1/2,3/4,1]:
    pu=solve(a); print(f"a={a:.3f} PU*={pu:.4f} PW*={pw:.4f} gap={pu-pw:.3f} logodds_gap={L(pu)-L(pw):.2f} share_of_a0={(L(pu)-L(pw))/(L(p0)-L(pw)):.2f}")
