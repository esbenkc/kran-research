# Rule D (lenient CI-overlap): 95% CI of diff intersects [-.15,.15]. Same worlds as vera_rule_sim.py.
import numpy as np
rng=np.random.default_rng(7); R=20000
def v(p,n):
    p=np.clip(p,.5/n,1-.5/n); return p*(1-p)/n
for n in (30,45):
  for f,d in [(0.6,0.8),(0.7,0.5),(0.67,0.5)]:
    out=[]
    for g in (0,.1,.2,.3):
      y=max(f*d-g,0) if f*d-g>=0 else f*d+g
      fh=rng.binomial(n,f,R)/n; dh=rng.binomial(n,d,R)/n; yh=rng.binomial(n,y,R)/n
      diff=fh*dh-yh; se=np.sqrt(dh**2*v(fh,n)+fh**2*v(dh,n)+v(yh,n))
      out.append(f"gap{g:.1f}:{np.mean(np.abs(diff)-1.96*se<=.15):.2f}")
    print(n,(f,d),round(f*d,2)," ".join(out))
