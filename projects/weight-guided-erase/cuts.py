"""Compute all edits in float64 using rank-sized cores."""
import numpy as np


def spectrum(a,b):
    q,r=np.linalg.qr(a.T)
    t=np.linalg.qr(b,mode="r")
    _,s,vh=np.linalg.svd(2*t@r.T)
    return s,q@vh.T


def edit(a,b,limit,rng):
    s,v=spectrum(a,b)
    k=int((s>limit).sum())
    energy=s@s
    target=s[:k]@s[:k]
    q,r=np.linalg.qr(v.T@rng.standard_normal(v.shape))
    q*=np.where(np.diag(r)<0,-1,1)
    cost=((s[:,None]*q)**2).sum(axis=0)
    left=target
    loss=np.zeros(len(s))
    for j,e in enumerate(cost):
        if left<=0:
            break
        loss[j]=1-np.sqrt(max(0.,1-left/e))
        left-=e
    if k==len(s):
        loss[:]=1
    info=dict(s=s.tolist(),k=k,limit=limit,energy=energy,target=target,
              random_attenuation=loss.tolist())
    results=[]
    for arm,d,atten in [('real',v[:,:k],np.ones(k)),('random',v@q,loss)]:
        new=a-((a@d)*atten)@d.T
        if k==len(s):
            new=np.zeros_like(a)
        basis=np.linalg.qr(b,mode='r')
        remaining=np.linalg.norm(2*basis@new)**2
        displacement=np.linalg.norm(2*basis@(a-new))**2
        top_loss=float(((v[:,0]@d)**2)@atten)
        assert abs(energy-remaining-target)<1e-9*energy
        info[arm]=dict(remaining=remaining,edit2=displacement,top_loss=top_loss,
                       rank=len(s)-int((atten==1).sum()))
        results.append(new.astype('float32'))
    return results,info
