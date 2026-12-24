"""Run from projects/idle-backup-switch. Python 3, standard library."""
import json, math, statistics as st
from pathlib import Path
prompts = list(map(json.loads,Path('inputs/prompts.jsonl').read_text().splitlines()))
dev = [p['id'] for p in prompts if p['split']=='dev']
def ranking(row,n,remain):
    assert set(map(int,row))==remain
    assert all(len(v)==n and all(map(math.isfinite,v)) for v in row.values())
    return sorted(remain,key=lambda h:(st.mean(row[str(h)]),h))
def switches(d,k):
    a,b=d['off'],d['margins'][k]
    assert len(a)==len(b)==len(d['ids']) and all(map(math.isfinite,a+b))
    ids={p for p,x,y in zip(d['ids'],a,b) if x<0<y}
    assert len(ids)==d['counts'][k]
    return ids
def swap_tail(d,k):
    # Randomly reverse probe assignment on each pair. Only opposite signs can switch.
    n=sum(x*y<0 for x,y in zip(d['off'],d['margins'][k]))
    return sum(math.comb(n,i) for i in range(len(switches(d,k)),n+1))/2**n
d=json.loads(Path('data/pilot/s99_256.json').read_text())
assert len(set(dev))==64 and dev[:32]==d['rank_ids'] and dev[32:]==d['ids']
r=ranking(d['kl'][0],32,set(range(32)))
assert r==d['initial'] and r[:1]==d['sets']['greedy']
print('pilot first head, mean KL',r[0],st.mean(d['kl'][0][str(r[0])]))
f,c=[switches(d,k) for k in ('intact','greedy')]
print('F C retained lost gained',len(f),len(c),len(f&c),len(f-c),len(c-f))
for k in ['intact','greedy']:
    print(k,'failed',sorted(set(d['ids'])-switches(d,k)),'mean margin',st.mean(d['margins'][k]),'exact orientation null tail',swap_tail(d,k))
assert 0<len(f)<=2*len(c)
print('pilot passed, excluded from main')

if not Path('data/main/s0_1024.json').exists():
    raise SystemExit('pilot only')
import numpy as np
test=[p['id'] for p in prompts if p['split']=='test']
assert len(set(test))==128
eligible=[]; catches=[]; blocks=[]
for seed in range(3):
    d=json.loads(Path(f'data/main/s{seed}_1024.json').read_text())
    assert d['ids']==test and d['rank_ids']==dev
    pool=set(range(32)); greedy=[]
    assert len(d['kl'])==8
    for step,row in enumerate(d['kl']):
        order=ranking(row,64,pool)
        if step==0:
            assert order==d['initial']
            static=order[:8]
        greedy.append(order[0])
        pool.remove(order[0])
    assert greedy==d['sets']['greedy'] and static==d['sets']['static']
    print('seed',seed,'fixed',static,'reranked',greedy)
    ids={k:switches(d,k) for k in d['counts']}
    f=ids['intact']; s=ids['static']; g=ids['greedy']
    singles=[len(ids[f'h{i}']) for i in range(32)]
    eligible.append(bool(f) and min(singles)>=103)
    catches.append((4*len(s)<len(f),4*len(g)<len(f)))
    print('F static greedy',len(f),len(s),len(g),'single range',min(singles),max(singles),'eligible',eligible[-1],'catches',catches[-1])
    print('new switches fixed greedy',len(s-f),len(g-f),'intact orientation null',swap_tail(d,'intact'))
    print('mean probed A-B intact static greedy',*[st.mean(d['margins'][k]) for k in ('intact','static','greedy')])
    controls=[]
    for j in range(50):
        target=set(np.random.default_rng(1000+j).choice(32,8,replace=False))
        k,=[k for k,v in d['sets'].items() if set(v)==target and len(v)==8]
        controls.append(len(ids[k]))
    print('random 5/50/95 counts',np.percentile(controls,[5,50,95]),'ratios',np.percentile(controls,[5,50,95])/len(f))
    blocks.append([[int(p in arm) for p in test] for arm in (f,s,g)])
status='UNCONFIRMED' if not all(eligible) else ('CONFIRMED' if sum(not a for a,b in catches)>=2 and all(b for a,b in catches) else 'REJECTED')
print(status)
def ratios(counts):
    a,b=(counts[...,i]/counts[...,0] for i in (1,2))
    return np.stack([a,b,a-b],axis=-1)
x=np.asarray(blocks)
observed=ratios(x.sum(-1))
print('static greedy difference',observed)
mu=observed.mean(0)
hw=4.30265273*observed.std(axis=0,ddof=1)/math.sqrt(3)
print('means',mu,'t95',mu-hw,mu+hw)
draws=np.random.default_rng(49298).multinomial(128,np.full(128,1/128),size=20000)
raw=np.einsum('skt,dt->dsk',x,draws)
ok=(raw[:,:,0]>0).all(1)
print('undefined',sum(~ok),'paired prompt CI means',np.percentile(ratios(raw[ok]).mean(1),[2.5,97.5],axis=0))
for i in range(3):
    d=json.loads(Path(f'data/main/s{i}_1024.json').read_text())
    means=[st.mean(d['kl'][0][str(h)]) for h in range(32)]
    edge=sorted(means)[7]
    tied=[h for h,m in enumerate(means) if m==edge]
    random_keys=[k for k,v in d['sets'].items() if len(v)==8 and k not in ('greedy','static')]
    assert len(random_keys)==50
    print(i,'fixed cutoff',edge,'tied at cutoff',tied,'random catches',sum(4*len(switches(d,k))<len(switches(d,'intact')) for k in random_keys))
    if i==1:
        print('test0576',d['ids'][0],d['off'][0],*[d['margins'][k][0] for k in ('intact','h23','static','greedy')])
        print('fixed only',sorted(switches(d,'static')-switches(d,'greedy')))
# One shared random list per draw, preserving correlation across starts.
data=[json.loads(Path(f'data/main/s{i}_1024.json').read_text()) for i in range(3)]
hits=[]
for j in range(50):
    k=f'r{j}'
    expected=set(np.random.default_rng(1000+j).choice(32,8,replace=False))
    assert all(set(d['sets'][k])==expected for d in data)
    hits.append(sum(4*len(switches(d,k))<len(switches(d,'intact')) for d in data))
print('shared random lists catching 0/1/2/3 starts',[hits.count(i) for i in range(4)])
