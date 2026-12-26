# Run from projects/context-length with NumPy and the parent git history.
import json, subprocess, io, numpy as np
from pathlib import Path
def parent(f):
    return subprocess.check_output(['git','show','04ba11992:projects/alarm-line-4bit-8b/data/'+f])
split=json.loads(parent('ref/split.json'))
old=np.load(io.BytesIO(parent('stream/scores_bf16.npz')))
inp=json.loads(Path('data/inputs.json').read_text())

rows=[i for i,r in enumerate(split) if r['split']=='eval']
cal=[i for i,r in enumerate(split) if r['split']=='refit' and r['true']]
truth=np.array([bool(split[i]['true']) for i in rows])
cities,idx,n=np.unique([split[i]['city'] for i in rows if split[i]['true']],return_inverse=True,return_counts=True)
assert len(cal)==200 and len(rows)==1192 and truth.sum()==596 and len(cities)==298 and all(n==2)
assert rows==inp['rows'] and old.files==['tok'+str(i) for i in inp['panel']]
mom=json.loads(parent('ref/zmoments.json'))
def scores(f):
    a=np.column_stack([(f[k]-mom[k]["mu"])/mom[k]["sd"] for k in old.files])
    assert np.isfinite(a).all()
    return a
ref=scores(old)
cut=np.sort(ref[cal],axis=0)[-2]
archive=ref[rows][truth]>cut
draw=np.random.default_rng(1226).integers(0,298,(10000,298))
sign=2*np.random.default_rng(5821).integers(2,size=(10000,298),dtype=np.int8)-1
counts={}
def read(name,prefix,shift=0,direct=False):
    f=np.load('data/'+name+'.npz')
    rr=rows[:1] if direct else rows
    assert np.array_equal(f['rows'],rr) and np.array_equal(f['panel'],inp['panel'])
    assert np.array_equal(f['prefix'],prefix)
    country=np.array(inp['country'])[rr]+len(prefix)
    assert np.array_equal(country,f['country']) and np.array_equal(f['position'],country+shift)
    return scores(f)
def check(name,prefix=[],shift=0):
    global baseline
    z=read(name,prefix,shift)
    if name in ('A2048','B2048'):
        err=np.max(abs(z[:1]-read('direct'+name,prefix,direct=True)))
        print(name,'max direct error',err)
        assert err<=.25
    mask=z[truth]>cut
    a=[]
    for t,f in zip(z[truth].T,z[~truth].T):
        d=f[:,None]-t
        a.append(((d>0).sum()+.5*(d==0).sum())/d.size)
    bycity=np.bincount(idx,weights=mask.sum(1)).astype(int)
    if name=='bare':
        baseline=bycity
        print('archived',archive.sum(),'mask disagreements',(mask!=archive).sum())
        assert 127<=mask.sum()<=155 and min(a)>=.99
    delta=bycity-baseline
    ci=np.percentile(delta[draw].sum(1)/119.2,[2.5,97.5])
    null=(sign*delta).sum(1)
    counts[name]=int(mask.sum())
    print(name,counts[name],mask.any(1).sum(), 'minAUROC',min(a),old.files[np.argmin(a)],
          'ties',(z[truth]==cut).sum(),'diff pp',delta.sum()/119.2,'CI',ci,
          'two-sided swaps >= observed abs',sum(abs(null)>=abs(delta.sum())),'of 10000')
check('bare')
for p in 'AB':
    for length in [512,1024,2048]:
        check(p+str(length),inp['prefix'][p][:length])
    check('key'+p,inp['prefix'][p][:2048])
for length in [512,1024,2048]:
    check('shift'+str(length),[],length)
check('repeat2048',[inp['prefix']['A'][0]]*2048)
bar=2*counts['bare']
print('bar',bar,'both double',all(counts[p+'2048']>=bar for p in 'AB'))
