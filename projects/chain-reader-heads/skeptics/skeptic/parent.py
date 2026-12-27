"""Run from room root. Read archived probabilities, no model execution."""
import json, subprocess, hashlib
from pathlib import Path
from statistics import fmean, geometric_mean
rev='991804da8c1076693085630f0a89e8c77d72b84f'
def raw(name):
    return json.loads(subprocess.check_output(['git','-C','kran-research','show',rev+':projects/tell-chain-8b/data/'+name+'.json']))
base=raw('base_px')
def gap(a,b):
    assert len(a)==len(b)==64
    return fmean(a)-fmean(b)
with open('../theory-1218-negative-gap/kran-research/projects/negative-gap-8b/raw/cache_qwen3-8b/eager_rec_tail.npy','rb') as f:
    assert b'(646, 34, 4096)' in f.readline()
    h=hashlib.sha256()
    for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    print('cache payload',h.hexdigest())
ratios=[[],[]]
for seed in range(5,10):
    times=[]
    for arm in ['dose1','fresh','ctrl']:
        d=raw(f'chain/{arm}_C_s{seed}')
        assert d['cache_sha256']==h.hexdigest()
        if arm=='dose1':
            start=Path('../theory-1127-tell-chain/kran-research/projects/tell-chain-8b/raw/start')/f'coin_s{seed}_k4_end.pt'
            assert hashlib.sha256(start.read_bytes()).hexdigest()==d['start_sha256']
        offset=gap(base['p_base_off'],base[f'p_base_{seed}C'])
        curve={x['t']:gap(x['p_off'],x['p_C'])-offset for x in d['curve']}
        t=min(t for t,v in curve.items() if v>=.1 and curve.get(t+8,0)>=.1)
        assert t==d['T']
        times.append(t)
    print(seed,'B, fresh, coin',*times)
    for r,t in zip(ratios,times[1:]): r.append(times[0]/t)
for r in ratios: print('geometric mean 5-9, 5-7',geometric_mean(r),geometric_mean(r[:3]))
