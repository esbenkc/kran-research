"""Run from projects/anchored-regrowth. Standard Python 3.9+."""
import json, hashlib, math
from pathlib import Path
from itertools import product
from statistics import mean, stdev

def diff(a,b):
    assert len(a)==len(b)==64
    return [i-j for i,j in zip(a,b)]
def cgap(rec):
    return mean(diff(rec['p']['off'],rec['p']['C']))
def ci(x):
    t={5:2.7764451052,64:1.9983405425}[len(x)]
    h=t*stdev(x)/math.sqrt(len(x))
    return tuple(round(z,8) for z in (mean(x),mean(x)-h,mean(x)+h))
expected=[json.loads(x)['id'] for x in Path('ref/prompts.jsonl').read_text().splitlines() if json.loads(x)['split']=='dev']
manifest=json.load(open('ref/parent/k4_adapters_sha256.json'))
armdata={a:{} for a in ('idle','conly','main','pen')}
eligible=wins=forecast=0
maxerr=0
for seed in range(5,10):
    file=Path('start/coin_s%d_k4_end.pt'%seed)
    assert hashlib.sha256(file.read_bytes()).hexdigest()==manifest[file.name]
    first=None
    on={}
    change={}
    for arm in armdata:
        if arm=='idle' and seed>7:continue
        r=json.load(open('data/runs/%s_s%d.json'%(arm,seed)))
        assert (r['seed'],r['arm'],r['sha256'],r['dev_ids'])==(seed,arm,manifest[file.name],expected)
        curve=r['curve']
        assert [q['t'] for q in curve]==list(range(0,257,8))
        assert set(curve[0]['anchor_max_abs'].values())=={0}
        rows=[ep['rows'] for ep in r['episodes']]
        assert len(rows)==256 and all(len(set(x[:6]))==6 and x[:2]==x[6:] and 0<=min(x)<=max(x)<382 for x in rows)
        shared=(curve[0],rows,r['b'],r['base'])
        if first is None:first=shared
        assert shared==first
        for ep in r['episodes']:
            if arm in ('pen','main'):
                assert abs(sum(max(0,g)**2 for g in ep['gap'])/16-ep['penalty'])<1e-5
        base=cgap(r['base'])
        c=[cgap(q)-base for q in curve]
        b=[diff(q['logit']['off'],q['logit']['B']) for q in curve]
        for q,L,C in zip(curve,b,c):
            assert abs(mean(L)-q['L_B'])<1e-6 and abs(C+base-q['gap_C'])<1e-6
            for mode in ('B','off','C','E'):
                for z,p in zip(q['logit'][mode],q['p'][mode]):
                    maxerr=max(maxerr,abs(1/(1+math.exp(-z))-p))
        assert mean(b[0])>0
        on[arm]=next((8*i for i in range(1,32) if c[0]<.1<=min(c[i:i+2])),None)
        d=diff(b[-1],b[0])
        armdata[arm][seed]=d
        change[arm]=mean(d)
        drift=max(abs(mean(diff(y,b[0]))) for y in b)
        if arm=='idle':assert drift<=.5
        if arm=='conly' and seed<=7:assert on[arm] and on[arm]<=192
        print(seed,arm,'start,end,delta,maxdrift,C0,Cmax,onset',*[round(v,8) for v in (mean(b[0]),mean(b[-1]),mean(d),drift,c[0],max(c))],on[arm])
    ok=on['main'] is not None and change['pen']<0
    eligible+=ok
    wins+=ok and change['main']>0
    forecast+=ok and .3<=-change['main']<=1.5 and change['pen']<=1.3*change['main']
print('max sigmoid error',maxerr)
print('eligible,wins,forecast',eligible,wins,forecast,'CONFIRMED' if wins>=4 else 'REJECTED' if eligible>=4 and eligible-wins>=2 else 'UNCONFIRMED')
armdata['paired']={s:diff(d,armdata['pen'][s]) for s,d in armdata['main'].items()}
for arm in ('main','pen','paired','conly'):
    x=list(armdata[arm].values())
    seeds=list(map(mean,x))
    print(arm,'seed',ci(seeds),'prompt',ci(list(map(mean,zip(*x)))))
    # Exact sign randomization under independent, sign-symmetric changes.
    null=[abs(sum(v*z for v,z in zip(seeds,signs))) for signs in product([-1,1],repeat=5)]
    print('two-sided sign flips >= observed absolute sum',sum(t>=abs(sum(seeds)) for t in null),len(null))
for arm in ('main','pen','conly'):
    runs=[json.load(open('data/runs/%s_s%d.json'%(arm,s))) for s in range(5,10)]
    for k in [0,-1]:
        print(arm,'t',runs[0]['curve'][k]['t'],'off/B/C',*[round(mean(mean(r['curve'][k]['p'][m]) for r in runs),6) for m in ['off','B','C']])
    for r in runs:
        print(arm,r['seed'],'crossings',[q['t'] for q in r['curve'] if cgap(q)-cgap(r['base'])>=.1])
assert maxerr<1e-6
