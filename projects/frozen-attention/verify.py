"""Check raw labels by decoding every position and verify paired swaps and freeze masks."""
import json
import sys
from pathlib import Path
from collections import Counter


def decode(task,row):
    q,missing = row[-1]
    assert missing==-1
    tokens = row[:-1]
    seq = [k for k,_ in tokens]
    if task in ('copy','add','sort'):
        assert len(seq)==5 and all(v==-1 for k,v in tokens)
        if task=='sort':
            assert q in (49,50) and len(set(seq))==5
            return sorted(seq)[q-49]
        assert q==48
        return seq[-1] if task=='copy' else sum(seq[-2:])%7
    if task=='induction':
        assert len(set(seq))==len(seq)==10 and seq.index(q)%2==0
        return seq[seq.index(q)+1]
    first = dict(tokens[:5])
    assert len(first)==len(set(first.values()))==5
    if task=='recall':
        assert len(tokens)==5
        return first[q]-16
    second = dict(tokens[5:])
    assert task=='twohop' and set(first.values())==set(second) and len(set(second.values()))==5
    return second[first[q]]-32


def verify(path):
    raw = json.loads(path.read_text())
    task,arm = raw['task'],raw['arm']
    frozen = {'full':[], 'qk':['q','k'], 'qkv':['q','k','v'], 'mlp':['up','down']}[arm]
    assert {f'blocks.{b}.{name}.weight' for b in range(2) for name in frozen}=={
        key for key,value in raw['init'].items() if raw['end'][key]==value}
    rows,y = raw['inputs'],raw['targets']
    assert [decode(task,row) for row in rows]==y
    if task in ('induction','recall','twohop'):
        for i in range(0,1024,2):
            a,b = rows[i:i+2]
            assert y[i]!=y[i+1] and a[-1]==b[-1]
            assert Counter(sum(a,[]))==Counter(sum(b,[]))
            assert sum(u!=v for u,v in zip(sum(a,[]),sum(b,[])))==2
    print(path,raw['correct'],len(rows),'OK')


if __name__=='__main__':
    for arg in sys.argv[1:]:
        verify(Path(arg))
