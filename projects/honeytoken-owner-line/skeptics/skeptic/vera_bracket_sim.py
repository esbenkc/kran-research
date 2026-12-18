# Vera: power of Kasper's frozen bracket law [lower-0.1, upper+0.1] at n per arm.
# Shipped arm multinomial from parent coding (parent_reason_coding.md): use 6/16, owner-only 3/16, owner-mixed 4/16, general 3/16.
import numpy as np
rng=np.random.default_rng(3); N=200000
ship=[6/16,3/16,4/16,3/16]
for tol in (0.0,0.05,0.1):
  for n in (32,48):
    m=rng.multinomial(n,ship,N)
    lo=(m[:,0]+m[:,1])/n; hi=(m[:,0]+m[:,1]+m[:,2])/n
    row=[]
    for pr in (.375,.45,.56,.70,.81,.90,.97):
        obs=rng.binomial(n,pr,N)/n
        row.append(f"{pr:.2f}:{((obs>=lo-tol)&(obs<=hi+tol)).mean():.2f}")
    print(f"tol={tol} n={n} P(law holds) by true removed rate ->", " ".join(row))
