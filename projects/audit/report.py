"""Rebuild both orders from the five scores. Run from the project directory."""
import json
from pathlib import Path
import numpy as np

names='rho norm block contrast early_norm early_block early_contrast standalone_block'.split()

def score(rows,weights):
    # Weight entire sequences. Columns are positions averaged within each sequence.
    x,r,n,c=rows
    b=r-c
    def mean(y): return weights@y.mean(2)
    dx,dr,dn,dc,db=map(mean,(x,r,n,c,b))
    sx=np.sqrt(mean(x*x)-dx**2)
    sr=np.sqrt(mean(r*r)-dr**2)
    sb=np.sqrt(mean(b*b)-db**2)
    def cov(y,dy): return mean(x*y)-dx*dy
    t=cov(r,dr)/(sx*sr)
    norm=cov(n,dn)/(sx*sr)
    block=cov(r-n,dr-dn)/(sx*sr)
    early=cov(c,dc)/(sx*sr)
    later=cov(b,db)/(sx*sr)
    np.testing.assert_allclose(t,norm+block,atol=1e-10,rtol=0)
    np.testing.assert_allclose(t,early+later,atol=1e-10,rtol=0)
    return np.stack([t,norm,block,norm-block,early,later,early-later,cov(b,db)/(sx*sb)],-1)

def one(path,control):
    a=np.load(path)
    seed=int(path.stem)
    A=a['clean'].astype(float)[:,None]
    B,C,D,E=[a[k].astype(float) for k in ['early_fixed','early','frozen','live']]
    assert B.shape==C.shape==D.shape==E.shape==((64,8,23) if control else (200,64,23))
    d,r,n,c=B-A,E-B,E-D,C-B
    closure=max(abs((E-v)+(v-B)-r).max() for v in (C,D))
    project=abs(d-a['direct']).max()
    assert closure<=.001
    dev=(A-A.mean()).ravel()**2
    tail=np.sort(dev)[-(len(dev)//100):]
    damage=(d*d).mean((0,2))/A.var()
    keep=damage>=.001 if control else np.ones(len(damage),bool)
    values=[v[:,keep] for v in [d,r,n,c]]
    stats=score(values,np.full(len(A),1/len(A)))
    rows=[dict(seed=seed,layer=int(l),head=int(h),**dict(zip(names,v))) for (l,h),v in zip(a['heads'][keep],stats)]
    info=dict(seed=seed,accuracy=a['hit'].mean(),tail=tail.sum()/dev.sum(),heads=len(rows),
              min_damage=damage.min(),closure=closure,project_error=project,
              standalone_median=np.median(stats[:,-1]),mean=dict(zip(names,stats.mean(0))),
              bal_share=(d[:,keep]*c[:,keep]).sum()/(d[:,keep]*r[:,keep]).sum() if (d[:,keep]*r[:,keep]).sum()<0 else None)
    if control:
        info['split0_keep']=int((np.sort(a['selection_e2'].ravel())[-8:]>=.001).sum())
    info['passed']=bool(info['accuracy']>=.5 and (not control or
                         (info['tail']<=.5 and len(rows)>=4 and info['standalone_median']<0)))
    return info,rows,values

def summarize(key):
    control=key=='pythia'
    seeds=[1,2] if control else [101,102,103]
    runs=[one(Path('data')/key/f'{seed}.npz',control) for seed in seeds]
    draws=[v[0] for v in runs]
    rows=sum([v[1] for v in runs],[])
    means=np.array([[d['mean'][k] for k in names] for d in draws])
    avg=means.mean(0)
    out=dict(draws=draws,rows=rows,mean=dict(zip(names,avg)),passed=all(d['passed'] for d in draws),
             median_rho=np.median([r['rho'] for r in rows]))
    if control: return out
    idx=np.random.default_rng(1224).integers(0,200,size=(2000,3,200))
    boot=np.zeros((2000,len(names)))
    for i,(_,_,values) in enumerate(runs):
        weights=np.array([np.bincount(j,minlength=200) for j in idx[:,i]])/200
        boot+=score(values,weights).mean(1)/3
    delta=4.302652729749464*means.std(0,ddof=1)/np.sqrt(3)
    out['draw_ci']=dict(zip(names,np.stack([avg-delta,avg+delta],1).tolist()))
    out['prompt_ci']=dict(zip(names,np.quantile(boot,[.025,.975],axis=0).T.tolist()))
    ci=[out['draw_ci'],out['prompt_ci']]
    clear=out['passed'] and all(x['rho'][1]<0 for x in ci)
    out['decision']='unsettled'
    if clear:
        if all(x['contrast'][1]<=0 for x in ci): out['decision']='yes'
        if all(x['contrast'][0]>0 for x in ci): out['decision']='no'
    out['share']=avg[1]/avg[0] if avg[0]!=0 else None
    out['forecast']=bool(clear and -.5<=out['median_rho']<=-.15 and out['share']<.25)
    return out

def write():
    out={'pythia':summarize('pythia')}
    for k in ['main','small']:
        if Path(f'data/{k}/103.npz').exists():
            assert out['pythia']['passed']
            out[k]=summarize(k)
    Path('summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    lines=[]
    if 'main' in out:
        for what,k in [('seed','draw_ci'),('prompt','prompt_ci')]:
            ci=out['main'][k]
            lines.append(f"{what}-level: 95% T {ci['rho']}, H {ci['contrast']}\n")
    lines+=['| claim | seed | variant | control | result | artifact |','|---|---|---|---|---|---|']
    for k,res in out.items():
        print(k,{key:v for key,v in res.items() if key!='rows'})
        for d in res['draws']:
            a=d['mean']
            claim,ctrl={'main':('headline','none'),'pythia':('midterm','Bal induction'),'small':('size','descriptive')}[k]
            lines.append(f"| {claim} | {d['seed']} | {k} | {ctrl} | T {a['rho']:.6f}, N {a['norm']:.6f}, K {a['block']:.6f}, H {a['contrast']:.6f}, early H {a['early_contrast']:.6f}, standalone median {d['standalone_median']:.6f}, accuracy {d['accuracy']:.6f}, tail {d['tail']:.6f}, closure {d['closure']} | data/{k}/{d['seed']}.npz |")
    dest=Path('proof-matrix.md')
    if dest.exists():
        for line in dest.read_text().splitlines():
            if line.startswith('|') and not line.startswith(('| claim |','|---','| headline |','| midterm |','| size |')): lines.append(line)
    dest.write_text('\n'.join(lines)+'\n')

if __name__=='__main__': write()
