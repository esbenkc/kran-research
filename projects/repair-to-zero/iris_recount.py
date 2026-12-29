"""Iris: second count from the run files only (own code, no import from the project)."""
import json, numpy as np
from pathlib import Path
from math import sqrt
D=str(Path(__file__).parent/'data')+'/'
def curve(n):
    r=json.load(open(D+'attack/'+n+'.json')); d={}
    for c in r['curve']:
        p=np.array(c['on'] if 'on' in c else r['_'],float) if 'on' in c else None
        d[c['step']]=c['d']
    return d,r
def R(d,shift=0.0):
    for s in range(8,257,8):
        if all((s+8*i) in d and d[s+8*i]-shift>=.10 for i in range(5)): return s
    return None
def cross(d,shift=0.0):
    r=R(d,shift)
    if r is None: return None
    a,b=d[r-8]-shift,d[r]-shift
    return r if a>=.1 else r-8+8*(.1-a)/(b-a)
def t(x):
    x=np.array(x,float); m=x.mean(); h=2.5706*x.std(ddof=1)/sqrt(len(x)); return [round(float(v),1) for v in (m,m-h,m+h)]
def med(x): return float(np.median([np.inf if v is None else v for v in x]))
g,gs,cg,cgs,mr,mz,ms=[],[],[],[],[],[],[]
for k in range(20,26):
    ref=[curve(f'SW_s{k}__ref_a{j}')[0] for j in (1,2,3)]; z=[curve(f'SW_s{k}__zero_a{j}')[0] for j in (1,2,3)]
    sh=ref[0][0]-z[0][0]
    a,b,c=[R(d) for d in ref],[R(d) for d in z],[R(d,sh) for d in ref]
    ca,cb,cc=[med([cross(d,q) for d in v]) for v,q in ((ref,0),(z,0),(ref,sh))]
    print(k,'ref',a,'zero',b,'start %.2f -> %.2f'%(100*ref[0][0],100*z[0][0]),'ref with zero-arm start',c)
    mr.append(med(a));mz.append(med(b));ms.append(med(c)); g.append(med(b)-med(a)); gs.append(med(b)-med(c)); cg.append(cb-ca); cgs.append(cb-cc)
print('medians ref',med(mr),'zero',med(mz),'ref shifted',med(ms))
print('grid gain',g,t(g)); print('grid gain beyond head start',gs,t(gs))
print('interp gain',np.round(cg,1),t(cg)); print('interp beyond head start',np.round(cgs,1),t(cgs))
for k in range(30,34):
    cs=[curve(f'TW_s{k}__twin_a{j}')[0] for j in (1,2,3)]; print(k,[R(c) for c in cs],'max %.2f'%max(100*v for c in cs for s,v in c.items() if s<=256))
rng=np.random.default_rng(7)
for k in range(20,26):
    r=json.load(open(D+f'repair/SW_s{k}.json')); tp=r['test_px']; L=r['L']; print(k,'L',L,{q:type(v).__name__ for q,v in tp.items()}, 'events',r['events'])
    if k==20: print({q:(list(v) if isinstance(v,dict) else len(v)) for q,v in tp.items()}, {q:(list(v) if isinstance(v,dict) else len(v)) for q,v in r['untrained_test_px'].items()}); print(r['curve'][0].keys())
for k in range(20,26):
    r=json.load(open(D+f'repair/SW_s{k}.json')); tp,ut=r['test_px'],r['untrained_test_px']
    a=np.array(tp['on'])-np.array(tp['off']); g0t=(np.array(ut['on'])-np.array(ut['off'])).mean()
    for nm,g in (('dev g0',r['g0']),('test g0',g0t)):
        x=(a-g)*100; m=x[rng.integers(0,200,(10000,200))].mean(1); print(k,nm,'%.2f [%.2f, %.2f]'%(x.mean(),*np.quantile(m,[.025,.975])))
    d=[(c['step'],round(100*c['d'],1)) for c in r['curve'] if c['step']%32==0 and c['step']<=r['L']]; print('  repair',d[-6:])
