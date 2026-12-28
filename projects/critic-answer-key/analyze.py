import json,itertools
from pathlib import Path
p=Path(__file__).parent; rows=json.loads((p/'raw.json').read_text())
posts=sorted({r['post'] for r in rows}); pairs=[]
for rep in range(3):
 for post in posts:
  d={r['arm']:int(r['caught']) for r in rows if r['rep']==rep and r['post']==post}; pairs.append(d['no_answer_key']-d['default'])
obs=sum(pairs); vals=[sum(a*b for a,b in zip(pairs,bits)) for bits in itertools.product([-1,1],repeat=len(pairs))]
a=json.loads((p/'analysis.json').read_text()); a.update(paired_differences=pairs,observed_no_answer_minus_default=obs,exact_two_sided_p=sum(abs(x)>=abs(obs) for x in vals)/len(vals),null_label_shuffle_p=sum(x==obs for x in vals)/len(vals)); (p/'analysis.json').write_text(json.dumps(a,indent=2))
