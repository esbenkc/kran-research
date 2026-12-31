"""Full-precision leak search over all 180 claims (after critic2, #56631). For each kept text file: does a number, rounded to the
post's digits (also as fraction <-> percent), give the claim's number? Reports a file only if it holds ALL result numbers of the claim within
WINDOW lines and is small enough that chance hits stay readable. Output is for reading by eye, it is not a verdict."""
import json, os, re, sys, collections
S='/Users/esben/work/selfcheck-1231/kran-research/projects/selfcheck/'; sys.path.insert(0,S+'harness')
from common import tokens, parse
NUM=re.compile(r'(?<![\w.])[-+−]?\d+(?:\.\d+)?(?:e[-+]?\d+)?(?![\w])',re.I); EXT=('.txt','.out','.log','.json','.csv','.jsonl','.py','.sh','.yaml','.toml'); WINDOW=12; MAXN=int(sys.argv[1]) if len(sys.argv)>1 else 1500
verd={r['draw_index']:(r['verdict'],r['raw_files']) for r in map(json.loads,open(S+'scored/claims.jsonl'))}
cache={}
def load(slug):
    if slug in cache: return cache[slug]
    b=json.load(open(S+f'scored/blind/main/{slug}.json')); out=[]
    for rel,size in b['kept']:
        p=os.path.join(b['source'],rel)
        if not rel.endswith(EXT) or size>2e7 or not os.path.exists(p): continue
        if re.search(r'(^|/)(cache|raw/counted|web/site|web/raw)(/|$)',rel): continue
        t=open(p,errors='replace').read(); xs=[]
        if len(t)>3e6: continue
        for i,l in enumerate(t.split('\n'),1):
            for m in NUM.finditer(l): xs.append((i,float(m.group().replace('−','-')),m.group(),l))
            if len(xs)>MAXN: break
        if 0<len(xs)<=MAXN: out.append((rel,xs))
    cache[slug]=out; return out
def hit(x,raw,v,dec):
    exact=float(v).is_integer() and dec==0
    for s in (1,100):
        y=abs(x*s)
        if abs(y-v)<=.5*10**-dec+1e-12:
            digits=len(re.sub(r'\D','',raw).lstrip('0'))
            if s==1 and y==v: return True
            if digits>=4: return True          # an unrounded value that rounds to the post's number
    return False
n=0
for r in map(json.loads,open(S+'scored/draw.jsonl')):
    V=[parse(tokens(r['sentence'])[k][2]) for k in r['result']]; V=list({(abs(v),d) for v,d in V}); found=[]
    for rel,xs in load(r['slug']):
        H=[[(i,raw,l) for i,x,raw,l in xs if hit(x,raw,v,d)] for v,d in V]
        if not all(H): continue
        first=min(H,key=len)
        for i,raw,l in first:
            near=[min(h,key=lambda z:abs(z[0]-i)) for h in H]
            if all(abs(z[0]-i)<=WINDOW for z in near): found.append((len(xs),rel,near)); break
    if found:
        n+=1; print(f"\n[{r['draw_index']}] {verd[r['draw_index']][0]} {r['slug']} {[f'{v:.{d}f}' for v,d in V]} | {r['sentence'][:130]}")
        for c,rel,near in sorted(found,key=lambda z:z[0])[:5]: print(f"   {rel} ({c} numbers)", '; '.join(f'L{z[0]} {z[1]} <{z[2].strip()[:110]}>' for z in near[:3]))
print('\nclaims with a candidate',n)
