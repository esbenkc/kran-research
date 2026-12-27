"""Independent replay from the room root using only prompt probabilities."""
import numpy as np, json, itertools as it, sys
from pathlib import Path
root=Path('kran-research/projects/chain-reader-heads/data/chain')
if not root.exists(): root=Path(__file__).resolve().parents[2]/"data/chain"
dev=None
def gap(x):
    a,b=map(np.asarray,(x['off'],x['on']))
    assert a.shape==b.shape==(64,) and np.all((0<=a)&(a<=1)&(0<=b)&(b<=1))
    return a-b
def read(name):
    global dev
    d=json.loads((root/(name+'.json')).read_text())
    if dev is None: dev=d['dev']
    assert dev==d['dev'] and d['complete']
    c=d['curve']
    assert [x['t'] for x in c]==list(range(0,16*len(c),16)) and len(c)<=76
    z=np.stack([gap(x)-gap(d['base']) for x in c])
    m=z.mean(axis=1)
    err=max(abs(m-[x['D'] for x in c]))
    assert err<1e-6,err
    passed=np.flatnonzero(np.minimum(m[1:],m[:-1])>=.1)
    t=int(passed[0])*16 if len(passed) else None
    print(name,'T',t,'last two',m[-2:],'max error',err,'heads',d['heads'])
    assert t==d['T'] and (t is not None or len(c)==76)
    return t,z
if __name__=='__main__':
    for name in sys.argv[1:]: read(name)
