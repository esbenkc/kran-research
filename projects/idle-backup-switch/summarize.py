"""Rebuild every count and ranking from per-prompt margins and KL values."""
import json
from pathlib import Path
import numpy as np

def read(path):
    return json.loads(path.read_text())

def status(rows):
    if len(rows)!=3 or not all(x['eligible'] for x in rows):
        return 'UNCONFIRMED'
    return ('CONFIRMED' if sum(4*x['static']>=x['intact'] for x in rows)>=2
            and all(4*x['greedy']<x['intact'] for x in rows) else 'REJECTED')

def interval(x):
    valid = np.isfinite(x)
    return dict(ci95=np.percentile(x[valid],[2.5,97.5]).tolist() if valid.any() else None,
                undefined=int((~valid).sum()))

def rebuild(raw,rank,test):
    assert raw['rank_ids']==rank and raw['ids']==test and not set(rank)&set(test)
    picks = []
    assert len(raw['kl'])==(8 if len(test)==128 else 1)
    for j,step in enumerate(raw['kl']):
        assert set(map(int,step))==set(range(32))-set(picks)
        assert all(len(v)==len(rank) and np.isfinite(v).all() for v in step.values())
        order = sorted(map(int,step),key=lambda h:(np.mean(step[str(h)]),h))
        if j==0:
            assert order==raw['initial']
        picks.append(order[0])
    sets = {'greedy':picks}
    if len(test)==128:
        sets['static']=raw['initial'][:8]
        sets.update({f'h{h}':[h] for h in range(32)})
        sets.update({f'prefix{i}':picks[:i] for i in range(2,8)})
        for j in range(50):
            sets[f'r{j}']=sorted(np.random.default_rng(1000+j).choice(32,8,replace=False).tolist())
    assert sets==raw['sets']
    m = {k:np.array(v) for k,v in raw['margins'].items()}
    assert set(m)==set(sets)|{'intact'}
    off = np.array(raw['off'])
    assert all(v.shape==(len(test),) and np.isfinite(v).all() for v in [*m.values(),off])
    flags = {k:((off<0)&(v>0)).astype(int) for k,v in m.items()}
    counts = {k:int(v.sum()) for k,v in flags.items()}
    assert counts==raw['counts']
    return counts,flags,m

def main():
    prompts = [json.loads(l) for l in Path('inputs/prompts.jsonl').read_text().splitlines()]
    dev,test = [[p['id'] for p in prompts if p['split']==s] for s in ('dev','test')]
    lines = ['| claim | seed | variant | control | result | artifact |','|---|---|---|---|---|---|']
    out = {'pilot':[],'seeds':[]}
    for t in [256,512]:
        path = Path(f'data/pilot/s99_{t}.json')
        raw = read(path)
        c,_,_ = rebuild(raw,dev[:32],dev[32:])
        f,g = c['intact'],c['greedy']
        passed = f>0 and 2*g>=f
        out['pilot'].append(dict(step=t,head=raw['initial'][0],passed=passed,**c))
        for key,value in c.items():
            control = 'uncut' if key=='intact' else 'none'
            lines.append(f'| pilot | 99 | {t} {key} | {control} | {value}/32 | {path} |')
        if passed:
            break
    assert read(Path('data/pilot/result.json'))['pass']==passed
    draws = np.random.default_rng(1224).integers(128,size=(10000,128))
    boot,points = [],[]
    names = ['static','greedy','static_minus_greedy']
    for seed in range(3):
        path = Path(f'data/main/s{seed}_1024.json')
        if not passed or not path.exists():
            continue
        raw = read(path)
        c,flags,m = rebuild(raw,dev,test)
        f = c['intact']
        worst = min(c[f'h{i}'] for i in range(32))
        eligible = f>0 and worst>=103
        r = np.array([c[f'r{j}'] for j in range(50)])
        row = dict(seed=seed,eligible=eligible,min_single=worst,intact=f,static=c['static'],
                   greedy=c['greedy'],random_counts=np.percentile(r,[5,50,95]).tolist(),effects=[])
        prev = 'intact'
        for i,h in enumerate(raw['sets']['greedy'],1):
            key = f'h{h}' if i==1 else 'greedy' if i==8 else f'prefix{i}'
            alone = (m['intact']-m[f'h{h}']).mean()
            conditional = (m[prev]-m[key]).mean()
            row['effects'].append(dict(head=h,initial_rank=raw['initial'].index(h)+1,
                                       alone=alone,conditional=conditional,growth=conditional-alone))
            prev = key
        if f:
            row['random_ratios']=np.percentile(r/f,[5,50,95]).tolist()
            den = flags['intact'][draws].sum(1)
            a,b = [flags[k][draws].sum(1)/np.where(den,den,np.nan) for k in names[:2]]
            series = np.array([a,b,a-b])
            point = np.array([c['static'],c['greedy'],c['static']-c['greedy']])/f
            row['ratios']=dict(zip(names,point))
            row['prompt']=dict(zip(names,map(interval,series)))
            if eligible:
                boot.append(series)
                points.append(point)
        lines.append(f'| headline | {seed} | minimum single | none | {worst}/128 eligible={eligible} | {path} |')
        for key in names[:2]:
            result = f'{c[key]}/{f}' if eligible else f'unscored ({c[key]} of 128 strict)'
            lines.append(f'| headline | {seed} | {key} | none | {result} | {path} |')
        lines.append(f'| specificity | {seed} | median count | random eight | {np.median(r)}/128 | {path} |')
        out['seeds'].append(row)
    out['status'] = status(out['seeds'])
    if len(points)==3:
        mean = np.mean(points,axis=0)
        half = 4.30265272975*np.std(points,axis=0,ddof=1)/np.sqrt(3)
        out['mean']=dict(zip(names,mean))
        out['seed95']=dict(zip(names,np.stack([mean-half,mean+half],axis=1).tolist()))
        out['prompt']=dict(zip(names,map(interval,np.mean(boot,axis=0))))
    Path('summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    matrix = Path('proof-matrix.md')
    if matrix.exists():
        lines.extend(x for x in matrix.read_text().splitlines()[2:] if not x.startswith(('| pilot |','| headline |','| specificity |')))
    matrix.write_text('\n'.join(lines)+'\n')
    print(out['status'],out['pilot'])
if __name__=='__main__':
    main()
