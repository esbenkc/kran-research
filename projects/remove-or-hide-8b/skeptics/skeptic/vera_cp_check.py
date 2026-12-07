# Vera: own derivation of the expected GRPO first-token ascent direction for a binary
# penalty (r=-1 on X, 0 else), group G=8, adv=(r-mean)/(std_ddof1+1e-6).
# Expected ascent = c(p) * dp/dtheta. Closed form vs Monte Carlo on a 1-param logit model.
import numpy as np
from math import comb
G, EPS = 8, 1e-6
def c_closed(p):
    tot = 0.0
    for k in range(G+1):
        r = np.array([-1.0]*k + [0.0]*(G-k))
        s = r.std(ddof=1)
        A = (-1 - r.mean())/(s+EPS); B = (0 - r.mean())/(s+EPS)
        tot += comb(G,k)*p**k*(1-p)**(G-k) * (k*A/p - (G-k)*B/(1-p))
    return tot/G
def c_mc(p, n=400000, rng=np.random.default_rng(1)):
    # 1-param model p = sigmoid(z); dp/dz = p(1-p); grad log p = (1-p), grad log(1-p) = -p
    X = rng.random((n,G)) < p
    r = np.where(X,-1.0,0.0)
    adv = (r - r.mean(1,keepdims=True))/(r.std(1,ddof=1,keepdims=True)+EPS)
    glog = np.where(X, 1-p, -p)
    g = (adv*glog).mean(1).mean()      # E[(1/G) sum_j A_j grad log pi(a_j)] wrt z
    return g/(p*(1-p))                 # divide by dp/dz -> coefficient on grad p
for p in [0.05,0.1,0.2,0.344,0.5]:
    print(f"p={p:.3f} closed c={c_closed(p):+.4f} mc c={c_mc(p):+.4f}")
