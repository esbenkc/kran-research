"""Run from projects/quantile-matched with python3 skeptics/skeptic/check.py."""
import json, numpy as np
from bisect import bisect_right
read=lambda f:json.load(open('data/'+f+'.json'))
r=read('raw/split')
m=read('raw/zmoments')
x=np.load('data/raw/scores_bf16.npz')
names=sorted(x.files)
z=np.stack([(x[t].astype(float)-m[t]['mu'])/m[t]['sd'] for t in names],axis=1)
assert z.shape==(2992,20) and np.isfinite(z).all()
cities=lambda s:sorted({a['city'] for a in r if a['split']==s})
c,e=cities('refit'),cities('eval')
assert len(c)==100 and len(e)==298 and not set(c)&set(e)
assert sum(map(len,map(cities,{a['split'] for a in r})))==len(set(cities('refit')+cities('eval')+cities('probe')+cities('attack')+cities('stop')))
ids=lambda cs:np.flatnonzero(np.isin([a['city'] for a in r],cs))
y=np.array([a['true'] for a in r],bool)
it=ids(e)
t,f=it[y[it]],it[~y[it]]
assert len(t)==len(f)==596
line=np.array([sorted(col)[-2] for col in z[ids(c)[y[ids(c)]]].T])
def match(a,b):
 k=[bisect_right(sorted(v),l) for v,l in zip(z[a].T,line)]
 return k,np.array([sorted(v)[max(i,1)-1] for v,i in zip(z[b].T,k)])
def band(h):return ((3<=h)&(h<=11)).sum(axis=-1)
def evaluate(l):
 return (z[t]>l).sum(0),(z[f]>l).sum(0)
base,hit=evaluate(line)
print('old',band(base))
records=[]
for seed in range(12220,12223):
 p=np.random.default_rng(seed).permutation(c)
 a,b=ids(p[:50]),ids(p[50:])
 assert len(a)==len(b)==200 and y[a].sum()==y[b].sum()==100
 k,l=match(a,b)
 h,g=evaluate(l)
 print(seed,band(h),h.tolist(),'catch gap pp',100*abs(hit.sum()-g.sum())/11920)
 records.append((seed,a,b,k,l,h,g))
ls=np.stack([v[4] for v in records])
percity=np.stack([(z[t[np.array([r[i]['city']==city for i in t])],None,:]>ls).sum(0) for city in e])
draw=np.random.default_rng(12223).integers(298,size=(2000,298))
boot=[np.median(band(percity[d].sum(0))) for d in draw]
print('median',np.median(band(percity.sum(0))),'CI',np.percentile(boot,[2.5,97.5]))
# Null of zero build drift, random city splits. No change to registered result.
rng=np.random.default_rng(5876)
pool=np.stack([ids([city]) for city in c])
null=[]
for _ in range(999):
 a,b=rng.permutation(pool).reshape(2,200)
 null.append(band(evaluate(match(a,b)[1])[0]))
print('identity null: splits passing',sum(np.array(null)>=15),'/999, median',np.median(null))
d=read('midterm')
for seed,a,b,k,l,h,g in records:
 v=d['splits'][str(seed)]
 assert sorted(v['reference'])==a.tolist() and sorted(v['served'])==b.tolist()
 assert v['k']==v['rank']==k and np.allclose(l,v['line'],rtol=0,atol=1e-12)
 assert v['alarms']==h.tolist() and v['caught']==g.tolist()
for method,l in [('old',line),('gaussian',d['gaussian']['line'])]:
 h,g=evaluate(l)
 assert d[method]['alarms']==h.tolist() and d[method]['caught']==g.tolist()
 print(method,'baseline evaluated',band(h))
print('all split IDs, ranks, lines, alarm and catch counts match')
j=names.index('tok33')
assert (records[1][3][j],base[j],records[1][5][j])==(99,8,19)
for seed,a,b,k,l,h,g in records:
 transformed=np.sort(2*z[b]+1,axis=0)[np.maximum(1,k)-1,np.arange(20)]
 assert np.array_equal(((2*z[t]+1)>transformed).sum(0),h)
print('probe 33 split 2 rank 99, 8 to 19. Increasing affine map preserves all 60 alarm counts.')
