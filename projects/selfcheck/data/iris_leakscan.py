"""After the run, before the counts: does one line of a kept text file hold ALL result numbers of a claim (two or more distinct numbers, any length)?
Catches small numbers that the harness scan (three digits or more) skips. Reads no checker answers."""
import json, os, re, sys
S='/Users/esben/work/selfcheck-1231/kran-research/projects/selfcheck/'; sys.path.insert(0,S+'harness')
from common import tokens, parse
EXT=('.txt','.out','.log','.json','.csv','.py','.md','.sh','.yaml','.toml'); n=0
for r in map(json.loads,open(S+'scored/draw.jsonl')):
    try: V={abs(parse(tokens(r['sentence'])[k][2])[0]) for k in r['result']}
    except Exception as e: print('SKIP',r['draw_index'],e); continue
    root=f"/Users/Shared/selfcheck-blind/main/{r['slug']}/copy/files"
    if len(V)<2 or not os.path.isdir(root): continue
    n+=1; hits=[]
    for b,_,ff in os.walk(root):
        for f in ff:
            p=os.path.join(b,f)
            if not f.endswith(EXT) or os.path.getsize(p)>2e5: continue
            for i,l in enumerate(open(p,errors='replace'),1):
                if len(l)>3000: continue
                X={abs(float(x)) for x in re.findall(r'\d+(?:\.\d+)?',l)}
                if all(any(abs(x-v)<1e-9 or abs(x*100-v)<1e-6 for x in X) for v in V): hits.append(f'{p[len(root)+1:]}:{i}: {l.strip()[:150]}'); break
    if hits: print(f"\n[{r['draw_index']}] {r['slug']} {sorted(V)} in {len(hits)} files"); [print('   ',h) for h in hits[:4]]
print('scanned claims',n)
