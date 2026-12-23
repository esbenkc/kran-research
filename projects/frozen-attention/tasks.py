"""One row per prompt. Each position is [symbol, optional second symbol or -1]."""
import numpy as np

TASKS = ('copy','add','induction','recall','twohop','sort')
ARMS = ('full','qk','qkv','mlp')
LOOKUP = TASKS[2:5]


def generate(task, n, rng, size, paired=False):
    assert task in TASKS and n in (4,5,6)
    assert not paired or task in LOOKUP
    rows = np.arange(size)

    def sample(k):
        return rng.random((size,16)).argsort(axis=1)[:,:k]

    def singles(x):
        return np.stack([x, np.full_like(x,-1)], axis=-1)

    if task not in LOOKUP:
        q = np.full(size,48)
        if task == 'sort':
            x = sample(n)
            rank = rng.integers(2, size=size)
            q += rank+1
            y = np.sort(x,axis=1)[rows,rank]
        else:
            x = rng.integers(7 if task=='add' else 16, size=(size,n))
            y = x[:,-2:].sum(1)%7 if task=='add' else x[:,-1]
        return singles(np.column_stack([x,q])), y

    idx = rng.integers(n,size=size)
    if task == 'induction':
        a, b = np.split(sample(2*n),2,axis=1)
        body = singles(np.stack([a,b],axis=2).reshape(size,2*n))
        slot = 2*idx+1
        col, offset = 0, 0
    else:
        a, b = sample(n), sample(n)+16
        body = np.stack([a,b],axis=2)
        slot, col, offset = idx, 1, 16
        if task == 'twohop':
            order = rng.random((size,n)).argsort(axis=1)
            second = np.stack([b[rows[:,None],order],sample(n)+32],axis=2)
            body = np.concatenate([body,second],axis=1)
            slot = n + (order==idx[:,None]).argmax(1)
            offset = 32
    x = np.concatenate([body,singles(a[rows,idx,None])],axis=1)
    if paired:
        other = (slot//2 if not col else slot) + rng.integers(1,n,size=size)
        other %= n
        if not col:
            other = other*2+1
        elif task == 'twohop':
            other += n
        changed = x.copy()
        changed[rows,slot,col] = x[rows,other,col]
        changed[rows,other,col] = x[rows,slot,col]
        x = np.stack([x,changed],axis=1).reshape(2*size,-1,2)
        slot = np.repeat(slot,2)
    return x, x[np.arange(len(x)),slot,col]-offset


def test_set(task):
    paired = task in LOOKUP
    return generate(task,5,np.random.default_rng(12345),512 if paired else 1024,paired)
