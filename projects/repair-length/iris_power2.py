import re
src=open('iris_power.py').read().split("B=400")[0]
exec(src)
def arm(n,draws,seeds,s,delta=0):
    out=[]
    for d in range(draws):
        rep=rng.normal(0,s,(n,6,1,1))
        idx=rng.integers(0,3,(n,6,3,seeds)); v=np.take_along_axis(np.broadcast_to(base,(n,6,3,3)),idx,3)
        out.append(np.ceil((v+rep+delta+rng.normal(0,3,v.shape))/8)*8)
    return np.median(np.concatenate(out,3),3)
B=1000; bi=np.random.default_rng(1).integers(0,6,(1500,6))
price=lambda x: np.median(x,-2).min(-1)
print('draws x seeds | s | true b-c | YES (lo>0 & pt>=8) | NO (lo<=0, up<=8, pt<8) | not settled')
for dr,se in ((3,1),(3,2),(3,3)):
  for s in (0,6,12):
    for delta in (0,8,12,16):
      b=arm(B,dr,se,s,delta);c=arm(B,dr,se,s);y=n=0
      for i in range(B):
        pt=price(b[i])-price(c[i]); d=price(b[i][bi])-price(c[i][bi]); lo,hi=np.quantile(d,[.025,.975])
        if lo>0 and pt>=8:y+=1
        elif lo<=0 and hi<=8 and pt<8:n+=1
      print(f'{dr}x{se} | {s:2d} | {delta:2d} | {y/B:.2f} | {n/B:.2f} | {1-(y+n)/B:.2f}')
