"""Rebuild each edit in 16-dimensional coordinates. Run from project directory."""
import pickle, zipfile, json, collections
import numpy as np

def load(name):
    with zipfile.ZipFile('inputs/'+name+'.pt') as z:
        prefix=next(n[:-8] for n in z.namelist() if n.endswith('data.pkl'))
        class Reader(pickle.Unpickler):
            def find_class(self,module,name):
                return {('collections','OrderedDict'):collections.OrderedDict,
                    ('torch','FloatStorage'):np.float32,
                    ('torch._utils','_rebuild_tensor_v2'):tensor}[module,name]
            def persistent_load(self,id):
                assert id[1]==np.float32
                return np.frombuffer(z.read(prefix+'data/'+id[2]),'<f4')
        def tensor(a,offset,shape,stride,*args):
            assert offset==0 and stride==(shape[1],1)
            return a.reshape(shape).astype(float)
        return Reader(z.open(prefix+'data.pkl')).load()

def spectrum(d,key):
    layer,part=key.split('.')
    A,B=[next(v for n,v in d.items() if f'layers.{int(layer)-34}.' in n and f'.{part}.lora_{letter}.' in n) for letter in 'AB']
    basis,ra=np.linalg.qr(A.T)
    _,s,v=np.linalg.svd(2*np.einsum('ij,kj->ik',np.linalg.qr(B,mode='r'),ra))
    return s,np.einsum('ij,kj->ik',basis,v)

refs=[load('penall_s'+str(i)) for i in range(2)]
for i in (1,0,2):
    d=load('stack_s'+str(i))
    rng=np.random.default_rng(1220000+i)
    raw=json.load(open(f'data/gates/s{i}.json'))['modules']
    count=total=lost=top=targeted=random=0
    for key,m in raw.items():
        s,v=spectrum(d,key)
        threshold=max(spectrum(t,key)[0][0] for t in refs)
        k=sum(s>threshold)
        assert k==m['k']
        np.testing.assert_allclose(s,m['s'])
        q,r=np.linalg.qr(np.einsum('ji,jk->ik',v,rng.standard_normal(v.shape)))
        q*=np.sign(np.diag(r))
        e=(s*s)@(q*q)
        budget=s[:k]@s[:k]
        frac=np.clip((budget-np.r_[0,np.cumsum(e)[:-1]])/e,0,1)
        attenuation=1-np.sqrt(1-frac)
        np.testing.assert_allclose(attenuation,m['random_attenuation'],atol=1e-7)
        np.testing.assert_allclose(e@frac,budget)
        count+=k
        total+=s@s
        lost+=budget
        top+=s[0]**2
        targeted+=s[0]**2*(k>0)
        random+=s[0]**2*((q[0]**2)@attenuation)
    print(i,'selected',count,'energy fraction',lost/total,'top loss real/random',targeted/top,random/top)
