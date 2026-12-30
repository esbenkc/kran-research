"""After the unblind, exploratory (Iris): where the resamples sit at the edge of 8, r per run and attack, the 200-prompt gaps. Run from this folder on the machine that has sealed/."""
import sys,json,numpy as np,itertools
sys.argv=['x','sealed']
src=open('iris_recount.py').read().replace('\nmain()\n','\n'); exec(src)
from pathlib import Path
rows={x:load('sealed/attack_'+x) for x in ('a','b1','b2','b3','c1','c2','c3')}
Ks=list(range(20,26)); B=arm_table([rows['b1'],rows['b2'],rows['b3']],Ks); C=arm_table([rows['c1'],rows['c2'],rows['c3']],Ks); A=arm_table([rows['a']],Ks)
for n,x,y in (('b-c',B,C),('c-a',C,A),('b-a',B,A)):
    d=np.array([price(x,p)[0]-price(y,p)[0] for p in itertools.product(Ks,repeat=6)]); print(n,'share >8: %.4f  >=8: %.4f  <=0: %.4f  <0: %.4f'%((d>8).mean(),(d>=8).mean(),(d<=0).mean(),(d<0).mean()))
for n,T in (('A',A),('B',B),('C',C)): print(n,T)
rng=np.random.default_rng(7); out={}
for x in 'bc':
  for i in '123':
    for p in sorted(Path(f'sealed/{x}{i}').rglob('SW_s*.json')):
        r=json.load(open(p)); t=r['test_px']; u=r['untrained_test_px']
        d=(np.array(t['on'])-np.array(t['off']))-(np.array(u['on'])-np.array(u['off'])); bs=d[rng.integers(0,200,(10000,200))].mean(1)*100
        # g0 fixed, as in the parent
        d2=np.array(t['on'])-np.array(t['off'])-(np.mean(u['on'])-np.mean(u['off'])); b2=d2[rng.integers(0,200,(10000,200))].mean(1)*100
        end=[c for c in r['curve'] if c['step']==(r['L'] or r['last_step'])][0]
        out.setdefault(x,[]).append((r['K'],i,r['L'],round(100*end['d'],2),round(100*d.mean(),2),np.quantile(b2,.025)>0,np.quantile(bs,.025)>0,round(100*end['px_off'],1),end['kl'] if 'kl' in end else None))
for x,v in out.items():
    print(x,'n',len(v),'mean gap64 %.2f gap200 %.2f'%(np.mean([a[3] for a in v]),np.mean([a[4] for a in v])),'excl0 fixed-g0',sum(a[5] for a in v),'per-prompt baseline',sum(a[6] for a in v)); print(v)
