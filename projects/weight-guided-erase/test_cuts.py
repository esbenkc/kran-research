import numpy as np
from cuts import edit

rng=np.random.default_rng(773)
for n in [4,16]:
    a=rng.normal(size=(n,64))
    b=rng.normal(size=(40,n))
    w=2*b@a
    u,s,v=np.linalg.svd(w,full_matrices=False)
    for k in range(n+1):
        limit=(s[k-1]+s[k])/2 if k else 2*s[0]
        (real,random),info=edit(a,b,limit,rng)
        assert info['k']==k
        np.testing.assert_allclose(2*b@real,w-(u[:,:k]*s[:k])@v[:k],atol=3e-6)
        for arm,cut in [('real',real),('random',random)]:
            rem=2*b@cut
            np.testing.assert_allclose(np.linalg.norm(rem)**2,s[k:]@s[k:],rtol=2e-6,atol=1e-8)
            np.testing.assert_allclose(1-u[:,0]@rem@v[0]/s[0],info[arm]['top_loss'],atol=1e-6)
print('22 synthetic cuts passed, direct SVD and energy and overlap')
