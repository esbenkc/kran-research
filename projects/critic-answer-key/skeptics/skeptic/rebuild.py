import json,itertools,collections,hashlib
p='kran-research/projects/critic-answer-key/raw.json'
rows=json.load(open(p))
assert len(rows)==30
assert all(r['expected'] is True and r['source']!=r['planted'] for r in rows)
by=collections.Counter((r['arm'],r['caught']) for r in rows)
rates={a:sum(r['caught'] for r in rows if r['arm']==a)/sum(r['arm']==a for r in rows) for a in ['default','no_answer_key']}
# paired by exact (rep,post), and exhaustive sign flips over 15 pairs
pairs={}
for r in rows:pairs.setdefault((r['rep'],r['post']),{})[r['arm']]=int(r['caught'])
d=[v['no_answer_key']-v['default'] for v in pairs.values()]
obs=sum(d)
null=[]
for signs in itertools.product((-1,1),repeat=len(d)): null.append(sum(x*s for x,s in zip(d,signs)))
pval=(sum(abs(x)>=abs(obs) for x in null)/len(null))
out={'sha256':hashlib.sha256(open('kran-research/projects/critic-answer-key/raw.json','rb').read()).hexdigest(),'n':len(rows),'rates':rates,'paired_n':len(d),'paired_diffs':d,'observed_sum':obs,'exact_two_sided_p':pval,'audit_all_expected':all(r['expected'] for r in rows),'audit_all_changed':all(r['source']!=r['planted'] for r in rows)}
json.dump(out,open('swarm-oracle-1228-critic-answer-key/skeptic/rebuild.json','w'),indent=2)
print(json.dumps(out,indent=2))
