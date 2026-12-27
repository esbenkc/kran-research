from check import read, np
# Consistent on/off relabeling within each prompt over the entire path,
# including the untrained baseline. Conditional diagnostic only.
signs=np.random.default_rng(71227).choice([-1.,1.],size=(10000,64))
times=[]
for name in ('uncut_B_s5','uncut_fresh_s5','carrier_fresh_s5'):
    t,z=read(name)
    times.append(t)
    mean=z.mean(axis=1)
    print('checks',len(z),'peak',max(mean),'at',mean.argmax()*16,'max consecutive minimum',np.minimum(mean[1:],mean[:-1]).max())
    null=np.einsum('ij,kj->ik',signs,z)/64
    assert np.isfinite(null).all() and np.abs(null).max()<=np.abs(z).mean(axis=1).max()+1e-12
    print('null switches',sum(((null[:,1:]>=.1)&(null[:,:-1]>=.1)).any(axis=1)),'of',len(null),'max any sign bound',np.abs(z).mean(axis=1).max())
b,f,c=times
print('uncut',b/f,2*b<=f and f>0,'fresh cut gate',c is not None and c>0)
