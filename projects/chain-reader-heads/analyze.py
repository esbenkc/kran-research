"""Rebuild PREREG.md decisions from exact prompt probabilities."""
import itertools,json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).parent/'data'
SEEDS=(5,6,7)
def read(name):
    d=json.loads((ROOT/'chain'/f'{name}.json').read_text())
    assert d['complete']
    return d

def gap(row):
    return np.subtract(row['off'],row['on'])

def times(d,weights):
    series=d['curve']
    assert [r['t'] for r in series]==list(range(0,series[-1]['t']+1,16))
    delta=np.stack([gap(r)-gap(d['base']) for r in series])
    hi=weights @ delta.T >= .1
    found=hi[:,:-1]&hi[:,1:]
    t=16*found.argmax(axis=1)
    # At a truncated trajectory a last high can still be confirmed.
    lower=series[-1]['t']+16*(~hi[:,-1])
    return np.where(found.any(1),t,lower),np.where(found.any(1),t,np.inf)

def ratio(b,f):
    bl,bh=b
    fl,fh=f
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.where(fl>0,np.divide(bl,fh),0.),np.where(fl>0,np.divide(bh,fl),np.inf)

def decide(b,f):
    if f==0:return 'unresolved'
    if f is None:return 'miss' if b is not None and b<960 else 'unresolved'
    return 'hit' if b is None or 5*b>=4*f else 'miss'

def clean(x):
    return float(x) if np.isfinite(x) else 'infinity'

def interval(x):
    med=np.median(x,axis=1)
    return [clean(np.quantile(med[:,i],q,method='inverted_cdf'))
            for i,q in enumerate((.025,.975))]

def crossing(d):
    lo,hi=times(d,np.ones((1,64))/64)
    t=int(lo[0]) if np.isfinite(hi[0]) else None
    assert t==d['T'] and d['curve'][-1]['t']==(1200 if t is None else t+16)
    return t

def summarize():
    b,f=[crossing(read(f'uncut_{h}_s5')) for h in ('B','fresh')]
    result={'uncut':[b,f],'status':'UNCONFIRMED'}
    if b is None or not f or 2*b>f:return result
    if not crossing(read('carrier_fresh_s5')):return result
    draws=np.random.default_rng(1227).integers(0,64,(10000,64))
    weights=np.vstack([np.ones(64)]+[np.bincount(row,minlength=64) for row in draws])/64
    triples=np.array(list(itertools.product(range(3),repeat=3)))
    dev=read('uncut_B_s5')['dev']
    for key in ['carrier','random']:
        rows=[]
        bounds=[]
        for s in SEEDS:
            a=read(f'audit_s{s}')
            pair=[read(f'{key}_{h}_s{s}') for h in ('B','fresh')]
            assert all(d['dev']==dev and d['heads']==a[key] for d in pair)
            b,f=map(crossing,pair)
            bound=np.stack(ratio(*(times(d,weights) for d in pair)),axis=-1)
            bounds.append(bound)
            rows.append(dict(seed=s,B=b,fresh=f,decision=decide(b,f),
                             ratio=list(map(clean,bound[0])),heads=a[key],
                             before=a['probe']['raw']['gap'],after=a['joint'][key]['gap']))
        arr=np.stack(bounds,axis=1)
        result[key]=dict(rows=rows,median=list(map(clean,np.median(arr[0],axis=0))),
                         seed95=interval(arr[0][triples]),prompt95=interval(arr[1:]),
                         prompt_unresolved=int(np.sum(np.median(arr[1:,:,0],1)!=np.median(arr[1:,:,1],1))))
    decisions=[r['decision'] for r in result['carrier']['rows']]
    if decisions.count('hit')>=2:result['status']='CONFIRMED'
    if decisions.count('miss')>=2:result['status']='REJECTED'
    return result

if __name__=='__main__':
    report=json.dumps(summarize(),indent=2,allow_nan=False)
    print(report)
    (ROOT/'summary.json').write_text(report+'\n')
