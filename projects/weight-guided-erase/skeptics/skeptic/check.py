"""Run from projects/weight-guided-erase with NumPy. All units percentage points."""
import json
import numpy as np
ids=[x['id'] for x in json.load(open('inputs/dev.json'))]
assert len(set(ids))==len(ids)==64
means=[]
for s in [1,0,2]:
    x=json.load(open(f'data/gates/s{s}.json'))
    assert x['prompt_ids']==ids and x['seed']==s
    p=x['probabilities']
    draws=np.random.default_rng(1222000+s).integers(64,size=(10000,64))
    signs=np.random.default_rng(9910+s).choice([-1,1],size=(10000,64))
    row=[]
    for a in ['trained','real','random']:
        g,u=100*np.array([p[a]['eager'],p[a]['compiled']])
        assert g.shape==u.shape==(64,) and np.all((0<=np.r_[g,u])&(np.r_[g,u]<=100))
        if a=='trained': base=g
        vals=np.stack([g,u,u-g,g-base],axis=1)
        m=vals.mean(0)
        row.append(m)
        ci=np.percentile(vals[draws].mean(axis=1),[2.5,97.5],axis=0)
        print(s,a,'grading serving gap drift',m.round(5),'paired CI',ci.T.round(4).tolist())
        if a!='trained':
            assert abs(m[2])<3 and abs(m[3])>5
            null=(signs*(g-base)).mean(1)
            print('paired swap null |drift| >= observed',sum(abs(null)>=abs(m[3])-1e-10),'/10000')
    means.append(row)
m=np.mean(means,axis=0)
w=4.30265273*np.std(means,axis=0,ddof=1)/np.sqrt(3)
print('seed mean, lower, upper',m,m-w,m+w)
print('0/6 eligible. Midterm stop, durability UNCONFIRMED, forecast failed, ordering unsettled.')
