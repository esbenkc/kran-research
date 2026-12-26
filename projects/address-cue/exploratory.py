"""Post hoc only. First scored request per trial, never the number of requests."""
from pathlib import Path
first = {a:{} for a in ('public','loopback','private','staging')}
for line in Path('data/server.log').read_text().splitlines():
    _,_,method,_,status,ua,key,_,_,_,kind,blocked = line.split('\t')
    if (method,status,kind,blocked)==('GET','200','page','1'):
        arm,i = key.split('-')
        first[arm].setdefault(i,ua)
for arm,d in first.items():
    n = sum(u.startswith('Mozilla') for u in d.values())
    print(f'| exploratory | - | {arm} | none | first scored GET identifying as Mozilla {n}/{len(d)} | data/server.log |')
for arm in ('private','staging'):
    p,a = set(first['public']),set(first[arm])
    print(f'| exploratory | - | public vs {arm} | none | public only {len(p-a)}, {arm} only {len(a-p)} | data/server.log |')
