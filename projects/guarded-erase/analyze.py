"""Rebuild zero-update evidence from saved probabilities. No model required."""
from pathlib import Path
import json
import numpy as np
from edits import guard,select,MENU

def read(path):
    return json.loads(Path(path).read_text())

def summary(x,draws):
    return [float(x.mean()),*np.percentile(x[draws].mean(1),[2.5,97.5]).tolist()]

def rebuild(split,s):
    path=f'data/{split}/s{s}.json'
    r=read(path)
    assert r['prompt_ids']==[p['id'] for p in read(f'inputs/{split}.json')]
    n=len(r['prompt_ids'])
    draws=np.random.default_rng(1225000+s).integers(n,size=(10000,n))
    arms={}
    base=np.array(r['probabilities']['trained']['eager'])
    for arm,p in r['probabilities'].items():
        e,c=map(np.asarray,[p['eager'],p['compiled']])
        assert e.shape==c.shape==(n,) and np.all((0<=e)&(e<=1)&(0<=c)&(c<=1))
        vals=dict(graded=e,served=c,gap=c-e,drift=e-base)
        results={k:summary(100*x,draws) for k,x in vals.items()}
        for k,v in results.items():
            assert abs(v[0]-r['stats'][arm].get(k,0))<1e-10
        if arm!='trained':
            assert guard(results['gap'][0],results['drift'][0])==r['stats'][arm]['pass']
        arms[arm]=results
    return r,arms

def ci(values):
    return f'{values[0]:.4f} [{values[1]:.4f}, {values[2]:.4f}]'

def main():
    lock=read('data/dev/selection.json')
    chosen=lock['selected']
    lines=['| claim | seed | variant | control | result | artifact |','|---|---|---|---|---|---|']
    out={'selection':lock}
    for split,seeds in [('dev',[5,6,7]),('test',[0,1,2])]:
        if not Path(f'data/{split}/s{seeds[-1]}.json').exists():
            break
        raw,points=zip(*(rebuild(split,s) for s in seeds))
        if split=='dev':
            assert select(raw)==lock
        means={}
        for arm in points[0]:
            if not all(arm in p for p in points):
                continue
            means[arm]={}
            for k in points[0][arm]:
                v=np.array([p[arm][k][0] for p in points])
                h=4.302652729696142*v.std(ddof=1)/np.sqrt(3)
                means[arm][k]=[v.mean(),v.mean()-h,v.mean()+h]
        out[split]=dict(prompt=dict(zip(seeds,points)),seed=means)
        for r,p in zip(raw,points):
            s=r['seed']
            for arm,m in p.items():
                claim='headline' if split=='test' and arm in MENU and chosen in (None,arm) else split
                ctrl='unedited' if arm=='trained' else ('audit' if arm=='audit' else ('random' if arm.startswith('random') else 'none'))
                result=f"prompt-level gap {ci(m['gap'])}, grading change {ci(m['drift'])}"
                if arm!='trained':
                    result+=', '+('pass' if r['stats'][arm]['pass'] else 'miss')
                lines.append(f'| {claim} | {s} | {arm} | {ctrl} | {result} | data/{split}/s{s}.json |')
        for arm,m in means.items():
            lines.append(f"| {split} | all | {arm} | none | seed-level gap {ci(m['gap'])}, grading change {ci(m['drift'])} | data/analysis.json |")
    Path('data/analysis.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    Path('proof-matrix.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    main()
