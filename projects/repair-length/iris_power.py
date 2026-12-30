"""design check: b and c have the SAME true price; how often does each rule say NO / YES? noise = attack-seed spread of public runs + repair-draw noise s"""
import json,os,subprocess,numpy as np
G='/Users/esben/work/tamper-blue2-1229/kran-research'
red=json.loads(subprocess.check_output(['git','-C',G,'show','origin/swarm/tamper-red-1229:projects/attack-price/data/results.json']))['attacks']
blue=json.load(open(os.path.expanduser('~/work/tamper-blue-1229/kran-research/projects/repair-to-zero/data/results.json')))['runs']
K=[f'SW_s{k}' for k in range(20,26)]
f=lambda L:np.array([264. if x is None else x for x in L])
z=np.array([f(blue[k]['zero']['R_per_seed']) for k in K]); cp=np.array([f(red['copy_old_model']['R_per_seed'][k]) for k in K])*1.4; hi=np.array([f(red['learning_rate']['R_per_seed'][k]) for k in K])*1.2
base=np.stack([z,cp,hi],1) # run x attack x seed
rng=np.random.default_rng(0)
def arm(n,draws,s,delta=0,shared=None):
    out=[]
    for d in range(draws):
        rep=rng.normal(0,s,(n,6,1,1))
        idx=rng.integers(0,3,(n,6,3,3)); v=np.take_along_axis(np.broadcast_to(base,(n,6,3,3)),idx,3)
        out.append(np.ceil((v+rep+delta+rng.normal(0,3,v.shape))/8)*8)
    return np.median(np.concatenate(out,3),3) # n x 6 x 3
B=400; bi=np.random.default_rng(1).integers(0,6,(1000,6))
def price(x): return np.median(x,-2).min(-1)
from math import sqrt
for s in (0,6,12):
  for db,dc in ((1,1),(1,2),(2,2),(3,3)):
    for delta in (0,12):
      b=arm(B,db,s,delta); c=arm(B,dc,s)
      pt=price(b)-price(c); lo=[];hiq=[];tm=[];tl=[];tu=[]
      for i in range(B):
        d=price(b[i][bi])-price(c[i][bi]); lo.append(np.quantile(d,.025)); hiq.append(np.quantile(d,.975))
        x=b[i][:,np.median(b[i],0).argmin()]-c[i][:,np.median(c[i],0).argmin()]; m=x.mean();h=2.571*x.std(ddof=1)/sqrt(6); tl.append(m-h);tu.append(m+h)
      lo,hiq,tl,tu=map(np.array,(lo,hiq,tl,tu))
      print(f's={s:2d} b draws {db} c draws {dc} true b-c={delta:2d} | boot price: half-width {np.median(hiq-lo)/2:4.1f} up<8 {np.mean(hiq<8):.2f} up<=8 {np.mean(hiq<=8):.2f} up<12 {np.mean(hiq<12):.2f} lo>0 {np.mean(lo>0):.2f} lo>=8 {np.mean(lo>=8):.2f} | paired t dots: hw {np.median(tu-tl)/2:4.1f} up<8 {np.mean(tu<8):.2f} up<12 {np.mean(tu<12):.2f} lo>0 {np.mean(tl>0):.2f} lo>=8 {np.mean(tl>=8):.2f}')
