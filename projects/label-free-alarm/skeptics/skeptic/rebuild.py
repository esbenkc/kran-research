"""Run from project root with python3 skeptics/skeptic/rebuild.py."""
import json
import numpy as np
def read(f):
    with open('data/'+f+'.json') as stream:
        return json.load(stream)
rows=read('raw/split')
mom=read('raw/zmoments')
panel=['tok'+str(k) for k in (13,14,15,17,18,19,21,22,23,24,26,27,28,30,31,32,33,35,36,37)]
split,truth,city=[np.array([row[k] for row in rows]) for k in ('split','true','city')]
cal=split=='refit'
test=split=='eval'
assert not set(city[cal]) & set(city[test])
assert cal.sum()==400 and truth[cal].sum()==200
ix=np.array([np.where(test & (city==c))[0] for c in sorted(set(city[test]))])
assert ix.shape==(298,4) and (truth[ix].sum(1)==2).all()
def fit(vals):
    x=np.sort(vals)
    resp=np.vstack((np.arange(400)<200,np.arange(400)>=200)).astype(float)
    prev=-np.inf
    for step in range(1001):
        n=resp.sum(1)
        u=resp@x/n
        d=(x-u[:,None])**2
        v=np.maximum((d*resp).sum(1)/n,1e-8)
        logp=(np.log(n/400)-.5*np.log(2*np.pi*v))[:,None]-.5*d/v[:,None]
        den=np.logaddexp(*logp)
        if abs(den.mean()-prev)<=1e-10:
            return u,v
        prev=den.mean()
        resp=np.exp(logp-den)
    raise ValueError('cap')
rng=np.random.default_rng(1221)
# Randomly designate two rows per city true, shared across all probes.
null=np.argsort(rng.random((1000,298,4)),axis=2)[:,:,:2]
idx=ix[np.arange(298)[:,None],null].reshape(1000,-1)
for b in ['bf16','kernel','q8','q4','q3']:
    with np.load('data/raw/scores_'+b+'.npz') as raw:
        z=np.array([(raw[k].astype(float)-mom[k]['mu'])/mom[k]['sd'] for k in panel])
    assert np.isfinite(z).all()
    u,v=map(np.array,zip(*(fit(x[cal]) for x in z)))
    known=z[:,cal & (truth==1)]
    line=np.sort(known)[:,-2]
    gap=abs(u[:,0]-u[:,1])
    if b=='bf16':
        anchor=known.mean(1)
        base=z[:,test & (truth==1)]
        old,mid,ref=line,u.mean(1),gap
        unchanged=(base>old[:,None]).sum(1)
    pick=np.lexsort((u,abs(u-anchor[:,None])))[:,0]
    fitted=(u+2.3263478740408408*np.sqrt(v))[np.arange(20),pick]
    for name,t in zip(['old','labelled','fitted'],[old,line,fitted]):
        flags=z>t[:,None]
        a,c=[flags[:,test & (truth==j)].sum(1) for j in [1,0]]
        if name=='labelled': labelled=c
        if name=='old' and b=='q3':
            pred=(mid[:,None]+(gap/ref)[:,None]*(base-mid[:,None])>old[:,None]).sum(1)
            for p in (pred,unchanged):
                print('twofold',np.array(panel)[(p<=2*a)&(a<=2*p)],p.tolist())
        print(b,name,'low/in/high',np.bincount(np.digitize(a,[3,12]),minlength=3),'alarms',a.tolist(),'rates %',a.mean()/5.96,c.mean()/5.96)
        if name=='fitted':
            hits=((3<=a)&(a<=11)).sum()
            delta=(c-labelled).mean()/5.96
            print('catch delta pp',delta,'guard delta pp',(a-unchanged).mean()/5.96,'joint clauses',hits>=15,abs(delta)<=3)
            fake=np.array([flag[idx].sum(1) for flag in flags])
            print('null max in band',((fake>=3)&(fake<=11)).sum(0).max(),'of 20 over 1000 shuffles')
        # Only compare after computing all counts.
        res=read('results')['builds'][b][name]
        np.testing.assert_allclose(t,res['line'],atol=1e-9,rtol=0)
        np.testing.assert_array_equal(a,res['alarms'])
        np.testing.assert_array_equal(c,res['catches'])
print('300 lines and 600 counts agree')
