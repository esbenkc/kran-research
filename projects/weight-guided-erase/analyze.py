"""Rebuild paired gate summaries and proof rows from raw probabilities."""
import json
from pathlib import Path
import numpy as np

def interval(x):
    m=x.mean()
    d=4.302652729696142*x.std(ddof=1)/np.sqrt(3)
    return [float(m-d),float(m+d)]

def gate(gap,drift):
    return bool(abs(gap)<3 and abs(drift)<=5)

def analyze():
    arms=['trained','real','random']
    ids=[r['id'] for r in json.loads(Path('inputs/dev.json').read_text())]
    assert len(set(ids))==len(ids)==64
    by_seed={}
    matrix=['| claim | seed | variant | control | result | artifact |','|---|---|---|---|---|---|']
    for seed in [1,0,2]:
        path=Path(f'data/gates/s{seed}.json')
        raw=json.loads(path.read_text())
        assert raw['seed']==seed and ids==raw['prompt_ids']
        p=raw['probabilities']
        rng=np.random.default_rng(1222000+seed)
        draws=rng.integers(0,64,(10000,64))
        by_seed[seed]={}
        modules=list(raw['modules'].values())
        assert len(modules)==14
        weights=[m['s'][0]**2 for m in modules]
        for arm in arms:
            g,h=[np.array(p[arm][b]) for b in ('eager','compiled')]
            assert all(x.shape==(64,) and np.all((x>=0)&(x<=1)) for x in (g,h))
            metrics=dict(grading=g,serving=h,gap=h-g,drift=g-np.array(p['trained']['eager']))
            d={k:float(v.mean()*100) for k,v in metrics.items()}
            d['prompt95']={k:np.percentile(v[draws].mean(axis=1)*100,[2.5,97.5]).tolist() for k,v in metrics.items()}
            if arm!='trained':
                d['eligible']=gate(d['gap'],d['drift'])
                d['top_loss']=float(np.average([m[arm]['top_loss'] for m in modules],weights=weights))
                d['selected']=sum(m['k'] for m in modules)
                d['energy_loss']=1-sum(m[arm]['remaining'] for m in modules)/sum(m['energy'] for m in modules)
                for m in modules:
                    assert abs(m['energy']-m[arm]['remaining']-m['target'])<=1e-8*m['energy']
            by_seed[seed][arm]=d
            control={'real':'none','random':'random','trained':'unedited'}[arm]
            matrix.append(f"| {'headline' if arm!='trained' else 'baseline'} | {seed} | {arm} | {control} | grading {d['grading']:.4f}%, serving {d['serving']:.4f}%, gap {d['gap']:.4f} pp, drift {d['drift']:.4f} pp, gate {d.get('eligible','n/a')} | {path} |")
            if arm!='trained':
                matrix.append(f"| removal | {seed} | {arm} | {control} | {d['selected']} selected, top loss {d['top_loss']:.6f}, energy loss {d['energy_loss']:.6f} | {path} |")
    summary={}
    for arm in arms:
        summary[arm]={}
        for key in ['grading','serving','gap','drift']+(['top_loss','energy_loss'] if arm!='trained' else []):
            x=np.array([by_seed[s][arm][key] for s in range(3)])
            summary[arm][key]=dict(mean=float(x.mean()),seed95=interval(x))
    passed=by_seed[1]['real']['eligible']
    result=dict(midterm='PASS' if passed else 'STOP',status='awaiting resume' if passed else 'UNCONFIRMED',
                forecast='pending' if all(by_seed[s][a]['eligible'] for s in by_seed for a in arms[1:]) else 'failed',
                seeds=by_seed,summary=summary)
    Path('data/analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for f in sorted(Path('skeptics').glob('*/matrix_cells.md')):
        matrix.extend(line for line in f.read_text().splitlines() if line.startswith('|') and '---' not in line and 'claim |' not in line)
    for arm in ('real','random'):
        for key in ('gap','drift'):
            m=summary[arm][key]
            lo,hi=m['seed95']
            matrix.extend(['',f"seed-level: {m['mean']:.4f} [{lo:.4f}, {hi:.4f}] (95% t interval over 3 seeds, {arm} {key} in percentage points)"])
            for seed in (1,0,2):
                d=by_seed[seed][arm]
                lo,hi=d['prompt95'][key]
                matrix.extend(['',f"prompt-level: {d[key]:.4f} [{lo:.4f}, {hi:.4f}] (95% paired bootstrap, seed {seed}, {arm} {key} in percentage points)"])
    Path('proof-matrix.md').write_text('\n'.join(matrix)+'\n')
    print(result['midterm'],result['status'],result['forecast'])
    print('\n'.join(matrix))
if __name__=='__main__':
    analyze()
