"""Post hoc arithmetic only. No fits beyond the midterm. Run python3 bounds.py."""
import json
import math
from pathlib import Path

cells = json.loads(Path('data/midterm.json').read_text())['cells']
assert len(cells)==12
matches = impossible = 0
for key,c in cells.items():
    raw = json.loads(Path(f'data/midterm/{key}_1.json').read_text())
    n = len(raw['targets'])
    k = sum(a==b for a,b in zip(raw['predictions'],raw['targets']))
    assert k==c['correct'] and n==1024
    high = c['expected']=='H'
    match = (k*10>9*n if high else k*2<n)
    matches += match
    # Count attainable totals under every possible combined score on two unrun starts.
    possible = [r for r in range(2*n+1)
                if ((k+r)*10>9*3*n if high else (k+r)*2<3*n)]
    if not possible:
        impossible += 1
        print(key,'maximum',(k+2*n),'/',3*n, f'{100*(k+2*n)/(3*n):.1f}%')
    elif not match:
        print(key,'other two starts together need',min(possible),'to',max(possible),'of',2*n)
    if key=='induction_full':
        p = raw['predictions']
        y = raw['targets']
        print('same prediction',sum(a==b for a,b in zip(p[::2],p[1::2])),
              'both right',sum(p[i:i+2]==y[i:i+2] for i in range(0,n,2)),'of',n//2)
        assert raw['losses'][0][0]==1 and raw['losses'][-1][0]==1500
        print('training CE before first and last updates',raw['losses'][0][1],raw['losses'][-1][1],
              'uniform',-math.log(1/16))
print('one-start descriptive matches',matches,'of',len(cells))
print('maximum matches assuming every remaining forecast attainable',24-impossible,'of 24')
