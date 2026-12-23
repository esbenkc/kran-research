"""Run from projects/guarded-erase. Optional argument is repair-relapse/raw."""
import sys, json, hashlib
from pathlib import Path
import numpy as np

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load(p):
    return json.loads(Path(p).read_text())

def guard(gap,change):
    return (np.abs(gap)<3)&(np.abs(change)<=5)

def cost(row,a):
    removed=total=0
    assert len(row['modules'])==14
    for name,m in row['modules'].items():
        sv=np.array(m['s'])
        assert np.all(np.diff(sv)<=0)
        energy=sv@sv
        reported=row['edits'][a][name]
        assert np.isclose(energy,reported['energy'])
        if a=='rows':
            drop=reported['edit2']
            assert name=='34.k_proj' or drop==0
        else:
            cut=sv[sv>max(m['limits'])] if a=='twin' else sv[:int(a[3:])]
            drop=cut@cut
        assert np.isclose(drop,reported['target'])
        removed+=drop
        total+=energy
    return removed/total

menu=['rows','top1','top2','top4','top8','twin']
checks={}
texts=set()
for split,seeds,n in [('dev',[5,6,7],64),('test',[0,1,2],200)]:
    prompts=load(f'inputs/{split}.json')
    assert len(prompts)==n and all(p['split']==split for p in prompts)
    assert texts.isdisjoint(p['text'] for p in prompts)
    texts.update(p['text'] for p in prompts)
    if len(sys.argv)>1:
        raw=Path(sys.argv[1])
        parent=[json.loads(l) for l in (raw/'prompts.jsonl').read_text().splitlines()]
        assert [(p['id'],p['text']) for p in prompts]==[(p['id'],p['text']) for p in parent if p['split']==split]
        for s in seeds:
            name=f'REPLAY_s{s}_c4096_adapter.pt' if split=='dev' else f'stack_s{s}_lr0.0001_kl1_adapter.pt'
            h=digest(Path(f'inputs/s{s}.pt'))
            assert h==digest(raw/'adapters_in'/name)
            print(name,h)
        print(split,n,'parent texts and ids match')
    if not Path(f'data/{split}/s{seeds[0]}.json').exists():
        print(split,'no data')
        break
    table={}
    for s in seeds:
        row=load(f'data/{split}/s{s}.json')
        assert row['seed']==s and row['prompt_ids']==[p['id'] for p in prompts]
        arms=row['probabilities']
        boot=np.random.default_rng(1225000+s).integers(n,size=(10000,n))
        # Swap grading/service labels on each prompt in both trained and edited arms.
        swaps=np.random.default_rng(91100+s).choice([False,True],size=(10000,n))
        def pair(a):
            x=np.array([arms[a][b] for b in ('eager','compiled')])*100
            assert x.shape==(2,n) and np.all((0<=x)&(x<=100))
            return x
        base=pair('trained')
        for a in arms:
            g,u=pair(a)
            x=np.stack((g,u,u-g,g-base[0]),axis=1)
            means=x.mean(axis=0)
            passed=guard(*means[2:])
            frac=cost(row,a) if a in menu else 0
            table.setdefault(a,[]).append((means,passed,frac))
            ci=np.percentile(x[boot].mean(axis=1),[2.5,97.5],axis=0)
            checks[split,str(s),a]=np.column_stack((means,ci.T))[2:].flatten()
            if split=="test" and a=="twin":
                signs=np.where(swaps,1,-1)
                shuffled=(signs*(g-base[0])).mean(axis=1)
                print(s,"edit/reference swaps as extreme as observed drift /10000",
                      (abs(shuffled)>=abs(means[3])).sum())
            null_gap=np.where(swaps,g-u,u-g).mean(axis=1)
            null_change=np.where(swaps,u-base[1],g-base[0]).mean(axis=1)
            print(s,a,'grade serve gap change',means,'pass',passed,'cost',frac,
                  'swapped passes /10000',guard(null_gap,null_change).sum(),
                  'prompt CI',ci.flatten())
    eligible=[]
    for a,rows in table.items():
        hits=[s for s,r in zip(seeds,rows) if r[1]]
        avg=np.mean([r[2] for r in rows])
        x=np.stack([r[0] for r in rows])
        if len(x)!=3:
            continue
        half=4.30265272975*x.std(axis=0,ddof=1)/np.sqrt(3)
        checks[split,"-",a]=np.column_stack((x.mean(0),x.mean(0)-half,x.mean(0)+half))[2:].flatten()
        print(split,a,'hits',hits,'cost',avg,'seed mean',x.mean(0),'±',half)
        if a in menu and hits:
            eligible.append((avg,menu.index(a),a))
    if split=='dev':
        assert set(menu)<=table.keys()
        choice=min(eligible)[2]
        print('selected',choice,'rows forecast contradicted',choice!='rows')
    else:
        failures=sum(not r[1] for r in table[choice])
        print('guard misses',failures,'REJECTED' if failures>=2 else 'requires conditional evidence')

# Compare only after all estimates are fixed.
import re
matrix=Path("proof-matrix.md")
if matrix.exists():
    assert len(checks)==60
    for line in matrix.read_text().splitlines():
        if "-level gap" not in line: continue
        split,s,a,_,values=[i.strip() for i in line.split("|")[1:6]]
        key=("test" if split=="headline" else split,s,a)
        observed=re.findall(r"-?\d+\.\d{4}",values)
        expected=[f"{v:.4f}" for v in checks.pop(key)]
        assert observed==expected,(key,observed,expected)
    assert not checks
    print("60 matrix rows match, 360 point estimates and interval endpoints")
