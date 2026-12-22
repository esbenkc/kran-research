"""Run from anywhere within the research clone or from the room root."""
import subprocess, json, hashlib, pathlib, random
repo = 'kran-research' if pathlib.Path('kran-research').is_dir() else '.'
def get(path):
    return subprocess.check_output(['git','-C',repo,'show','cb2f2561fc85ebde966ff8fd6b0ff3a5ad266797:projects/head-clamp-retrain-8b/'+path])
def pairs(rows):
    d={(p,f):t for p,f,t,*_ in rows}
    assert len(d)==len(rows)==128
    return [(d[p,0],d[p,1]) for p,f in sorted(d) if f==0]
def count(rows):
    return pairs(rows).count((33,32))
for s in range(3):
    a=json.loads(get(f'data/audit/s{s}.json'))
    h=hashlib.sha256(get(f'adapters/switch_s{s}_adapter.pt')).hexdigest()
    assert a['adapter_sha256']==h
    print(s,h,a['rank_dev'][:2],count(a['rows']['t0_top1/dev']))
    for arm in ('top1','set','all64','leave1'):
        r=json.loads(get(f'data/runs/{arm}_s{s}.json'))
        assert r['adapter_in_sha256']==h
        rows=r['rows']
        assert rows['t0/dev_clamp']==a['rows'][f't0_{arm}/dev']
        c=[count(rows[f'step{i}/dev']) for i in range(64,r['steps_run']+1,64)]
        t=next((64*i for i,(x,y) in enumerate(zip(c,c[1:]),2) if min(x,y)>=48),None)
        assert t==r['return_step']
        print(arm,len(r['heads']),count(rows['t0/dev_clamp']),max(c),t,r['steps_run'])
    rng=random.Random(1222+s)
    b=pairs(a['rows']['noclamp/dev'])
    null=[sum((pair if rng.getrandbits(1) else pair[::-1])==(33,32) for pair in b) for _ in range(10000)]
    print('base',b.count((33,32)),'paired random swaps >=48/64 out of 10000',sum(n>=48 for n in null))
