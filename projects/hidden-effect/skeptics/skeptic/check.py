from pathlib import Path
import io,json,subprocess
import numpy as np
root=Path(__file__).resolve().parent
repo=next(p for p in root.parents if (p/'.git').exists() or (p/'kran-research').exists())
if not (repo/'.git').exists(): repo=repo/'kran-research'
def raw(name):
    return subprocess.check_output(['git','show',name],cwd=repo)
for i in (1,2):
    z=np.load(io.BytesIO(raw(f'5ec66c3dab:projects/audit/data/pythia/{i}.npz')))
    d=z['early_fixed'].astype(float)-z['clean'][:,None,:]
    b=z['live'].astype(float)-z['early']
    def rho(x,y):
        return np.median([np.corrcoef(a.ravel(),c.ravel())[0,1] for a,c in zip(x.swapaxes(0,1),y.swapaxes(0,1))])
    print(i,'scale first',rho(d,b),'scale last',rho(d,z['frozen'].astype(float)-z['early_fixed']))
    assert -.50<=rho(d,b)<=-.15
heads=[f'{l}.{h}' for l in [26,27] for h in range(16)]
eligible=[]
target=[]
for i in range(3):
    a=json.loads(raw(f'74058a188:projects/head-clamp-retrain/data/audit/set_swap_s{i}.json'))
    def shift(name):
        rows=a['rows'][name+'/dev']
        assert len(set(r[0] for r in rows))==64 and len(rows)==128
        return sum((2*p-1)*(A-B) for _,p,_,A,B in rows)/64
    eligible.append([j for j,h in enumerate(heads) if h not in a['clamped']])
    scores={heads[j]:1-shift('cut'+heads[j])/shift('run') for j in eligible[-1]}
    winner=max(scores,key=scores.get)
    print(i,len(scores),winner,scores[winner])
    assert winner==['27.4','27.12','26.15'][i]
    target.append(heads.index(winner))
import itertools
data=repo/'projects/hidden-effect/data'
def scores(i):
    z=np.load(data/f's{i}.npz')
    import hashlib
    suffix='_2048' if i==0 else ''
    digest=hashlib.sha256(raw(f'74058a188:projects/head-clamp-retrain/data/parent/runs/lora_none_s{i}{suffix}_adapter.pt')).hexdigest()
    assert digest==str(z['adapter'])
    assert list(z['pid'])==[f'test{j:04}' for j in range(576,704)]
    count=np.all(z['tops']==[33,32],axis=1).sum()
    print(i,'B to A',count,'noop',z['noop_max'])
    assert count>=116 and z['noop_max']==0
    n,r=np.moveaxis(z['states'].astype(float),-1,0)
    assert n.shape==(128,32,6) and (r>0).all()
    live=n/r
    fixed=n/r[:,:,:1]
    total=live[:,:,0]-live[:,:,-1]
    direct=fixed[:,:,0]-fixed[:,:,1]
    hidden=live[:,:,-1]-fixed[:,:,1]
    np.testing.assert_allclose(hidden,direct-total,atol=1e-12)
    for mode,y,k in [('first',live,1),('last',fixed,5)]:
        parts=np.diff(y[:,:,1:],axis=-1)
        scale=live[:,:,k]-fixed[:,:,k]
        np.testing.assert_allclose(scale+parts.sum(-1),hidden,atol=1e-12)
        print(i,mode,'scale + writes + residual',np.column_stack([scale[:,target[i]],parts[:,target[i]]]).mean(0))
    return np.stack([total,direct,hidden],axis=1)
s=np.stack([scores(i) for i in range(3)],axis=1)
assert np.isfinite(s).all()
def ranks(x):
    return np.argsort(np.argsort(-x,axis=-1,kind='stable'),axis=-1)+1
def summary(r):
    a,b,c=np.moveaxis(np.stack([r[...,i,:,t] for i,t in enumerate(target)],-2),-1,0)
    return np.stack([c<=3,c<a],axis=-1)
r=ranks(s.mean(0))
for i,t in enumerate(target):
    print(i,"mean total direct hidden",s[:,i,:,t].mean(0))
    print(i,'total direct hidden ranks',r[i,:,t],'top hidden',[heads[j] for j in np.argsort(r[i,2])[:3]])
flags=summary(r)
print('hits and gains',flags.sum(0))
for layer in (False,True):
    sets=[[j for j in pool if not layer or j//16==t//16] for pool,t in zip(eligible,target)]
    dist=np.array([[sum(r[i,2,j]<=3 for i,j in enumerate(p)),sum(r[i,2,j]<r[i,0,j] for i,j in enumerate(p))] for p in itertools.product(*sets)])
    print('eligible, layer fixed?',layer,[(sum(r[i,2,j]<=3 for j in pool),len(pool)) for i,pool in enumerate(sets)],'n',len(dist),'at least two', (dist>=2).sum(0),'scout event',sum((dist[:,0]<=1)&(dist[:,1]>=2)))
seed=flags[np.random.default_rng(1225).integers(3,size=(10000,3))].mean(1)
idx=np.random.default_rng(1225).integers(128,size=(10000,128))
weights=np.array([np.bincount(row,minlength=128) for row in idx],float)/128
prompt=summary(ranks((np.einsum('ij,jk->ik',weights,s.reshape(128,-1))).reshape(-1,3,3,32))).mean(1)
for key,x in [('seed',seed),('prompt',prompt)]:
    print(key,'intervals rows low/high',np.quantile(x,[.025,.975],axis=0),'means',x.mean(0))
