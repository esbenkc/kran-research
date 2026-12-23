"""Run with project directory as argument. Python and numpy only."""
import sys,json
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])/'data'
rng=np.random.default_rng(307)
def decode(t,x):
    a,b=zip(*x)
    q=a[-1]
    assert len(x)==(11 if t in ('induction','twohop') else 6)
    if t=='copy': return a[-2]
    if t=='add': return sum(a[-3:-1])%7
    if t=='sort':
        assert q in (49,50) and len(set(a[:-1]))==5
        return sorted(a[:-1])[q-49]
    if t=='induction':
        assert len(set(a[:-1]))==10 and a.index(q)%2==0 and q in a[:-1]
        return a[a.index(q)+1]
    links=dict(x[:-1])
    assert len(links)==len(set(b[:-1]))==len(x)-1
    if t=='recall': return links[q]-16
    assert set(b[:5])==set(a[5:10])
    return links[links[q]]-32

scores={}
for t in 'copy add induction recall twohop sort'.split():
    pair=t in ('induction','recall','twohop')
    for arm in ('full','qk'):
        name=t+'_'+arm
        d=json.loads((root/'midterm'/(name+'_1.json')).read_text())
        assert (d['task'],d['arm'],d['seed'])==(t,arm,1)
        assert d['losses'][-1][0]==1500
        if arm=='full': ref=d
        assert all(ref[k]==d[k] for k in ('init','inputs','batch_digest','targets'))
        frozen={f'blocks.{i}.{j}.weight' for i in (0,1) for j in 'qk'} if arm=='qk' else set()
        assert frozen==set(d['frozen'])=={k for k,v in d['init'].items() if v==d['end'][k]}
        x=np.array(d['inputs'])
        y=np.array([decode(t,r) for r in x])
        p=np.array(d['predictions'])
        assert y.shape==p.shape==(1024,) and y.tolist()==d['targets']
        assert d['lengths']==[x.shape[1]]*1024
        if pair:
            diff=x[::2]!=x[1::2]
            assert (diff.sum((1,2))==2).all() and not diff[:,-1].any()
            assert (np.sort(x[::2],axis=1)==np.sort(x[1::2],axis=1)).all()
            assert (y[::2]!=y[1::2]).all()
        right=p==y
        n=int(right.sum())
        scores[name]=n
        clusters=right.reshape(-1,2 if pair else 1).mean(1)
        ci=np.percentile(rng.choice(clusters,(2000,len(clusters))).mean(1),[2.5,97.5])
        # Paired null preserves each query and both candidate answers.
        if pair:
            swapped=y.reshape(-1,2)[:,::-1].flatten()
            null=np.where(rng.integers(2,size=(2000,512)).repeat(2,1),y,swapped)
        else:
            null=rng.permuted(np.tile(y,(2000,1)),axis=1)
        counts=(p==null).sum(1)
        print(name,n,round(n/1024,6),ci,'null mean/max',counts.mean(),counts.max(),
              'both correct',right.reshape(-1,2).all(1).sum() if pair else '-')
        cell=json.loads((root/'midterm.json').read_text())['cells'][name]
        assert cell['correct']==n==d['correct'] and cell['accuracy']==n/1024
        assert cell['seed_ci'] is None and np.max(abs(ci-cell['prompt_ci']))<0.01
passed=[k for k,v in scores.items() if k.endswith('_full') and v*100>95*1024]
low=[k for k,v in scores.items() if k.endswith('_qk') and v<512]
print('full >95%',passed,'qk <50%',low)
assert len(passed)<6 and not (root/'final').exists()
print('STOP UNCONFIRMED')
