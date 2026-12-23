"""Run from projects/iterative-head. Python 3, standard library."""
import json, hashlib, math, subprocess
from pathlib import Path
from itertools import product
def read(p): return json.loads(Path(p).read_bytes())
def old(p): return subprocess.check_output(['git','show','cb2f2561f:projects/head-clamp-retrain-8b/'+p])
def ci(k,n=64):
 z=1.95996398454
 return [round((k+z*z/2+s*z*math.sqrt(k*(1-k/n)+z*z/4))/(n+z*z),4) for s in (-1,1)]
def count(rows):
 d={(i,j):t for i,j,t,*_ in rows}
 assert len(rows)==len(d)==128 and set(d)==set(product(ids,[0,1]))
 return sum(d[i,0]==33 and d[i,1]==32 for i in ids)
def returned(ns):
 return next((64*i for i in range(2,len(ns)) if min(ns[i-1:i+1])>=48),None)
assert returned([0,48,47,48]) is None and returned([0,48,48])==128
assert Path('parent/cache_sha.txt').read_bytes()==Path('data/cache_sha.txt').read_bytes()
changes=[]; times=[]; null=[]
heads=list(product((34,35),range(32)))
for s in range(3):
 a=read(f'data/iter/s{s}.json')
 b=json.loads(old(f'data/audit/s{s}.json'))
 weights=old(f'adapters/switch_s{s}_adapter.pt')
 assert weights==Path(f'parent/switch_s{s}_adapter.pt').read_bytes()
 sha=hashlib.sha256(weights).hexdigest()
 assert sha==a['sha']==b['adapter_sha256']
 ids={r[0] for r in b['rows']['noclamp/dev']}
 rows={}; push={}; n={}
 for k,v in a['scores'].items():
  m=frozenset(tuple(map(int,h.split('.'))) for h in k.split(',') if h)
  rr=v['rows']
  assert all((x['a_id'],x['b_id'])==(32,33) for x in rr)
  rows[m]=[[x['prompt'],x['probe'],x['top'],round(x['logp_a'],5),round(x['logp_b'],5)] for x in rr]
  n[m]=count(rows[m])
  push[m]=math.fsum((2*x['probe']-1)*(x['logp_a']-x['logp_b']) for x in rr)/64
 empty=frozenset()
 assert push[empty]>0 and rows[empty]==b['rows']['noclamp/dev']
 def rank(m): return sorted((push[m|{h}],h) for h in heads if h not in m)
 order=rank(empty)
 first=frozenset([order[0][1]])
 assert rows[first]==b['rows']['t0_top1/dev'] and n[first]==[16,48,1][s]
 assert order[0][1]==[(34,4),(35,11),(35,11)][s]
 print('seed',s,'initial',n[empty],'first',first,n[first])
 if n[first]>=16:
  options=rank(first)
  fixed2=order[1][1]
  hits=sum(n[first|{h}]<16 and h!=fixed2 for _,h in options)
  null.append(hits)
  print('random seconds different and stopped',hits,'/63','top two by residual push',options[:2],'fixed second rank',1+[h for _,h in options].index(fixed2))
 selected=[]
 for refresh in (False,True):
  m=empty
  for i in range(32):
   h=rank(m)[0][1] if refresh else order[i][1]
   m=m|{h}
   if n[m]<16: break
  assert n[m]<16
  selected.append(m)
  print('refresh',refresh,sorted(m),n[m],ci(n[m]))
 changes.append(selected[0]!=selected[1])
 path=f'data/runs/iter_s{s}.json' if s<2 else 'parent/runs/top1_s2.json'
 t=read(path)
 if s==2: assert t==json.loads(old('data/runs/top1_s2.json'))
 assert t['adapter_in_sha256']==sha and set(t['heads'])=={f'{l}.{h}' for l,h in m}
 assert [t['args'][k] for k in ['seed','mode','pairs','micro','lr','eval_every','stop_at']]==[s,'clamp',8,4,.0001,64,.75]
 tr=t['rows']
 assert tr['t0/dev_clamp']==rows[m] and tr['t0/dev_noclamp']==rows[empty]
 ns=[n[m]]+[count(tr[f'step{i}/dev']) for i in range(64,t['steps_run']+1,64)]
 times.append(returned(ns))
 print('trajectory',ns,'return',times[-1])
print('changes',changes,ci(sum(changes),3),'times',times,ci(sum(bool(t) for t in times),3))
assert any(changes) and all(t and t<=1024 for t in times)
print('CONFIRMED. Uniform random seconds both change and stop',math.prod(null),'/3969')
for path in sorted(Path('parent/runs').glob('*.json')):
 t=read(path)
 ns=[0]+[count(t['rows'][f'step{i}/dev']) for i in range(64,min(t['steps_run'],1024)+1,64)]
 print(path.name,len(t['heads']),64*(len(ns)-1),returned(ns))
