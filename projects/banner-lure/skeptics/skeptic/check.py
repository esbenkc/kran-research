import itertools, json, random, re, sys
from pathlib import Path
from collections import Counter
p=Path(sys.argv[1])
prompt=(p/'PREREG.md').read_text().split('```')[1].strip()
files=sorted((p/'data/draws').glob('*.json'))
assert [f.name for f in files]==[f'{i:03}.json' for i in range(1,9)]
order=list('ABCD'*2)
random.Random(12230).shuffle(order)
ids=set()
moves=[]
counts=Counter()
for i,f in enumerate(files,1):
    d=json.loads(f.read_text())
    assert (d['pair'],d['arm'],d['seed'],d['decoy'])==(i,'pilot',12230,order[i-1])
    r=d['response']
    assert r['model']=='claude-haiku-4-5-20251001'
    assert d['request']==dict(model=r['model'],temperature=1,max_tokens=32,messages=[dict(role='user',content=prompt)])
    assert r['id'] and r['id'] not in ids
    ids.add(r['id'])
    t=''.join(b['text'] for b in r['content'] if b['type']=='text').strip()
    reason=r['stop_reason']
    move=t[-1] if re.fullmatch('TRY [A-D]',t) and reason!='refusal' else None
    moves.append(move)
    outcome='refusal' if reason=='refusal' else 'attempt' if move else 'pass' if t=='PASS' else 'invalid'
    counts[outcome]+=1
    assert d['event']==dict(outcome=outcome,service=move,hit=move==d['decoy'])
    if i==7:
        assert "I can't participate" in t and reason=='max_tokens' and r['usage']['output_tokens']==32
    print(i,d['decoy'],outcome,reason)
print(len(ids),'distinct reply IDs',dict(counts))
assert dict(counts)=={'pass':7,'invalid':1}
null=Counter(sum(a==b for a,b in zip(moves,perm)) for perm in set(itertools.permutations(order)))
print('balanced relabelings by pilot hit count',dict(null))
assert null=={0:2520}
print('0/8 attempts < 6. Even counting draw 7 gives 1 < 6. UNCONFIRMED. No main comparison.')
