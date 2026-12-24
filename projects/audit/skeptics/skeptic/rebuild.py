"""Run with python3 rebuild.py ../data from the receipt folder."""
import sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
def check(group,i):
    z=np.load(root/group/f'{i}.npz')
    py=group=='pythia'
    seed=17 if py else i
    rng=lambda k: np.random.default_rng([seed,0,k])
    for k,(name,size) in enumerate([('selection',32),('mean_ids',128),('tokens',64 if py else 200)]):
        if k==0 and not py: continue
        ids=rng(k).choice(z['pool'],(size,24))
        np.testing.assert_array_equal(z[name][:,1:],np.tile(ids,2))
    np.testing.assert_array_equal(z['target'],z['tokens'][:,26:])
    a=z['clean'].astype(float)[:,None,:]
    B,C,D,E=[z[key].astype(float) for key in ('early_fixed','early','frozen','live')]
    d=B-a
    err=np.abs(d-z['direct']).max()
    assert err<.001
    r=E-B
    center=lambda v:v-v.mean((0,2),keepdims=True)
    dot=lambda x,y:(center(x)*center(y)).sum((0,2))
    scale=np.sqrt(dot(d,d)*dot(r,r))
    T=dot(d,r)/scale
    print(group,i,z['revision'],'hit',z['hit'].mean(),'projection error',err)
    assert z['hit'].mean()>=.5
    if py:
        q=z['selection_e2']
        picks=sorted(np.ndindex(q.shape),key=lambda p:(q[p],p),reverse=True)[:8]
        np.testing.assert_array_equal(z['heads'],picks)
        damage=(d*d).mean((0,2))/a.var()
        sq=np.sort(center(a).ravel()**2)
        tail=sq[-(sq.size//100):].sum()/sq.sum()
        med=np.median(dot(d,E-C)/np.sqrt(dot(d,d)*dot(E-C,E-C)))
        print('tail, min select, min damage, Bal median, product share',tail,min(q[p] for p in picks),damage.min(),med,(d*(C-B)).sum()/(d*r).sum())
        assert tail<=.50 and med<0 and damage.min()>=.001 and (d*r).sum()<0
    else:
        g=rng(3)
        picks=np.concatenate([g.choice(b,16,replace=False) for b in np.array_split(np.arange(27),4) for b in [(16*b[:,None]+np.arange(16)).ravel()]])
        np.testing.assert_array_equal(z['heads'],np.array(divmod(picks,16)).T)
    for tag,n,b in [('early',C-B,E-C),('actual',E-D,D-B)]:
        N,K=dot(d,n)/scale,dot(d,b)/scale
        assert np.abs(n+b-r).max()<.001 and np.abs(T-N-K).max()<1e-10
        print(tag,'T N K H share',T.mean(),N.mean(),K.mean(),(N-K).mean(),N.mean()/T.mean())
    return d,r,n-b,T,N
for i in (1,2): check('pythia',i)

def report(group):
    draws=[check(group,i) for i in (101,102,103)]
    T,N=np.stack([row[3:] for row in draws],axis=1)
    print("weak, strong, negative, strong contribution, rest", (abs(T)<.05).sum(), (T<-.5).sum(), (T<0).sum(), T[T<-.5].sum()/T.size,T[T>=-.5].sum()/T.size)
    print('median T, share, mean T,N,K,H',np.median(T),N.mean()/T.mean(),T.mean(),N.mean(),(T-N).mean(),(2*N-T).mean())
    draws2=np.stack((T,2*N-T)).mean(-1)
    width=4.30265273*draws2.std(axis=1,ddof=1)/np.sqrt(3)
    print('t bounds T,H',draws2.mean(1)-width,draws2.mean(1)+width)
    # Sequence-level sums of all first and second moments.
    idx=np.random.default_rng(1224).integers(200,size=(2000,3,200))
    boot=np.zeros((2,2000))
    null=np.zeros((2,199))
    rng=np.random.default_rng(427)
    for j,(d,r,h,_,_) in enumerate(draws):
        counts=np.stack([np.bincount(row,minlength=200) for row in idx[:,j]])
        def avg(x): return np.einsum('ij,jk->ik',counts,x.mean(2))/200
        m=avg(d)
        denom=np.sqrt((avg(d*d)-m*m)*(avg(r*r)-avg(r)**2))
        for k,y in enumerate((r,h)):
            boot[k]+=((avg(d*y)-m*avg(y))/denom).mean(1)/3
        # Same sequence permutation across heads and positions, preserving position effects.
        center=lambda x:x-x.mean((0,2),keepdims=True)
        sd=lambda x:x.std((0,2),keepdims=True)
        u=center(d)/sd(d)
        v=np.stack([center(y)/sd(r) for y in (r,h)])
        for t in range(null.shape[1]):
            null[:,t]+=(v*u[rng.permutation(200)]).mean((1,2,3))/3
    print('bootstrap T,H',np.quantile(boot,[.025,.975],axis=1))
    print('shuffle means, min, max, T <= observed',null.mean(1),null.min(1),null.max(1),sum(null[0]<=T.mean()))
for group in ('main','small'):
    if (root/group/'103.npz').exists(): report(group)
if (root/'main/103.npz').exists():
    all_heads=set()
    for i in (101,102,103):
        z=np.load(root/f'main/{i}.npz')
        all_heads.update(map(tuple,z['heads']))
        if i==102:
            j=list(map(tuple,z['heads'])).index((21,11))
            print('102 L21 H11, position 27',j,z['target'][0,2],z['clean'][0,2],*[z[key][0,j,2] for key in ('early_fixed','early','frozen','live')])
    print('distinct heads',len(all_heads))
