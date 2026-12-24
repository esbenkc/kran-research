"""Verify prompt, head, and equation identities without using report.py."""
import json
from pathlib import Path
import numpy as np

for name,model in json.load(open('summary.json')).items():
    largest=projection=closure=0.
    seen=set()
    for draw in model['draws']:
        seed=draw['seed']
        p=name=='pythia'
        z=np.load(Path('data')/name/f'{seed}.npz')
        for split,key in ((1,'mean_ids'),(2,'tokens')):
            ids=z[key]
            gen=np.random.default_rng([17 if p else seed,0,split])
            words=gen.choice(z['pool'],(len(ids),24))
            assert np.all(ids[:,0]==(0 if p else 151645))
            np.testing.assert_array_equal(ids[:,1:25],words)
            np.testing.assert_array_equal(ids[:,25:],words)
        np.testing.assert_array_equal(z['target'],z['tokens'][:,26:])
        if p:
            e2=z['selection_e2'].ravel()
            ix=np.argsort(e2,kind='stable')[::-1][:8]
            np.testing.assert_array_equal(z['heads'],np.stack([ix//12,ix%12],1))
        else:
            rng=np.random.default_rng([seed,0,3])
            ix=np.concatenate([rng.choice(np.arange(a,b),size=16,replace=False)
                              for a,b in ((0,112),(112,224),(224,336),(336,432))])
            np.testing.assert_array_equal(z['heads'],np.stack([ix//16,ix%16],1))
        A=z['clean'].astype(float).ravel()
        B,C,D,E=[z[k].astype(float).transpose(1,0,2).reshape(len(ix),-1)
                 for k in ('early_fixed','early','frozen','live')]
        d=B-A
        r=E-B
        projection=max(projection,np.max(abs(d-z['direct'].transpose(1,0,2).reshape(d.shape))))
        for j,(layer,head) in enumerate(z['heads']):
            seen.add((int(layer),int(head)))
            row,=[a for a in model['rows'] if (a['seed'],a['layer'],a['head'])==(seed,layer,head)]
            for prefix,n,b in (('',E-D,D-B),('early_',C-B,E-C)):
                closure=max(closure,np.max(abs(n[j]+b[j]-r[j])))
                mat=np.cov([d[j],n[j],b[j],r[j]],ddof=0)
                s=np.std(d[j])*np.std(r[j])
                norm,block=mat[0,1:3]/s
                t=np.corrcoef(d[j],r[j])[0,1]
                largest=max(largest,abs(t-norm-block),abs(row['rho']-t),
                            abs(row[prefix+'norm']-norm),abs(row[prefix+'block']-block),
                            abs(row[prefix+'contrast']-(norm-block)))
    assert closure<=1e-3 and projection<=1e-3 and largest<1e-10
    print(name,len(model['rows']),'observations',len(seen),'layer/head pairs',
          'max direct projection error',projection,'max closure',closure,'max equation error',largest)
