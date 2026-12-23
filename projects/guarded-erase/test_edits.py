import numpy as np
from edits import *

assert guard(-2.999,5) and guard(2.999,-5)
for sign in (-1,1):
    assert not guard(sign*3,0) and not guard(0,sign*5.001)
rng=np.random.default_rng(7)
a,b=rng.normal(size=(16,80)),rng.normal(size=(35,16))
s,v=spectrum(a,b)
x=rng.normal(size=(3,80))
x[2]=x[1]
d=span(x)
assert d.shape==(80,2)
for arm in MENU:
    new,info=edit(a,b,s,v,s[4],d,arm)
    null,_=edit(a,b,s,v,s[4],None,'random',rng,info['target'])
    for aa in [new,null]:
        np.testing.assert_allclose(np.linalg.norm(2*b@aa)**2,info['energy']-info['target'],rtol=1e-6)
    if arm=='rows':
        assert np.linalg.norm(new@x.T)<1e-5
    else:
        k=4 if arm=='twin' else int(arm[3:])
        np.testing.assert_allclose(info['target'],s[:k]@s[:k])
results=[dict(seed=i,stats={a:{'pass':False,'fraction':j/10} for j,a in enumerate(MENU)}) for i in range(3)]
assert select(results)['selected'] is None
for r in results:
    r['stats']['top2']['pass']=True
results[0]['stats']['top1']['pass']=True
assert select(results)['selected']=='top1'
print('PASS signed boundaries, rank deficiency, six edits, matched energy, selection and fallback')
