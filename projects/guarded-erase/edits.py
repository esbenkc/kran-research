"""Right projections in fp64. The adapter adds 2BA."""
import numpy as np

MENU=['rows','top1','top2','top4','top8','twin']

def spectrum(a,b):
    q,r=np.linalg.qr(a.T)
    t=np.linalg.qr(b,mode="r")
    _,s,vh=np.linalg.svd(2*t@r.T)
    return s,q@vh.T

def span(delta):
    u,s,_=np.linalg.svd(delta.T,full_matrices=False)
    return u[:,s>max(delta.shape)*np.finfo(float).eps*s[0]]

def random_cut(a,s,v,target,rng):
    q,r=np.linalg.qr(v.T@rng.standard_normal(v.shape))
    q*=np.where(np.diag(r)<0,-1,1)
    cost=((s[:,None]*q)**2).sum(axis=0)
    left=target
    attenuation=np.zeros(len(s))
    for j,e in enumerate(cost):
        if left<=0:
            break
        attenuation[j]=1-np.sqrt(max(0.,1-left/e)) if e else 1.
        left-=e
    if target>=s@s:
        return np.zeros_like(a)
    d=v@q
    return a-((a@d)*attenuation)@d.T

def edit(a,b,s,v,limit,d,arm,rng=None,target=None):
    if arm=='rows':
        new=a-(a@d)@d.T if d is not None else a
    elif arm=='random':
        new=random_cut(a,s,v,target,rng)
    else:
        k=int((s>limit).sum()) if arm=='twin' else int(arm[3:])
        new=a-(a@v[:,:k])@v[:,:k].T if k<len(s) else np.zeros_like(a)
    t=np.linalg.qr(b,mode='r')
    energy=float(s@s)
    drop=float(np.linalg.norm(2*t@(a-new))**2)
    if arm=='random':
        actual=energy-np.linalg.norm(2*t@new)**2
        assert abs(actual-target)<=1.e-9*energy
    else:
        target=min(energy,drop)
    return new.astype('float32'),dict(energy=energy,target=target,edit2=drop)

def metrics(rec):
    e,c=[100*np.mean(rec[k]) for k in ['eager','compiled']]
    return dict(graded=e,served=c,gap=c-e)

def guard(gap,drift):
    return abs(gap)<3 and abs(drift)<=5

def select(results):
    summary={}
    for arm in MENU:
        hits=[r['seed'] for r in results if r['stats'][arm]['pass']]
        cost=np.mean([r['stats'][arm]['fraction'] for r in results])
        summary[arm]=dict(hits=hits,cost=cost)
    chosen=min((a for a in MENU if summary[a]['hits']),key=lambda a:summary[a]['cost'],default=None)
    return dict(selected=chosen,summary=summary)
