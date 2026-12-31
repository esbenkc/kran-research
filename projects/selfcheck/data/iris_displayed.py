"""Which MATCH claims had their answer DISPLAYED to the checker by a read command (no computation in that command)?
Goes through all session logs. A hit = one read command's output holds, within 6 lines, every result number of the claim: printed exactly,
or as a number with 4+ digits that rounds to it (also fraction <-> percent). For reading by eye."""
import json,re,sys
S='/Users/esben/work/selfcheck-1231/kran-research/projects/selfcheck/'; sys.path.insert(0,S+'harness')
from common import tokens, parse
NUM=re.compile(r'(?<![\w.])[-+−]?\d+(?:\.\d+)?(?:e[-+]?\d+)?(?![\w])',re.I)
def hit(raw,v,d):
    x=abs(float(raw.replace('−','-'))); n=len(re.sub(r'\D','',raw).lstrip('0'))
    return any(abs(x*s-v)<=.5*10**-d+1e-12 and (n>=4 or (s==1 and x==v)) for s in (1,100))
rows=[r for r in map(json.loads,open(S+'scored/claims.jsonl')) if r['verdict']=='MATCH']; draw={r['draw_index']:r for r in map(json.loads,open(S+'scored/draw.jsonl'))}
sess={}; tot=0
for slug in {r['slug'] for r in rows}:
    sess[slug]=[]
    for l in open(S+f'scored/sessions/main/{slug}.jsonl'):
        try: it=(json.loads(l).get('item') or {})
        except ValueError: continue
        if it.get('type')=='command_execution' and it.get('aggregated_output'):
            sess[slug].append((it['command'],it['aggregated_output'])); tot+=1
out=0
for r in rows:
    q=draw[r['draw_index']]; V=list({(abs(v),d) for v,d in (parse(tokens(q['sentence'])[k][2]) for k in q['result'])}); found=[]
    small=all(d==0 and v<100 for v,d in V)
    for c,o in sess[r['slug']]:
        if re.search(r'python|awk|jq |node|perl|uv run|<<',c.split('question.md')[-1]): continue
        L=o.split('\n'); X=[(i,m.group(),l) for i,l in enumerate(L) for m in NUM.finditer(l) if len(l)<4000]
        H=[[(i,a,l) for i,a,l in X if hit(a,v,d)] for v,d in V]
        if not all(H): continue
        for i,a,l in min(H,key=len):
            near=[min(h,key=lambda z:abs(z[0]-i)) for h in H]
            if all(abs(z[0]-i)<=6 for z in near): found.append((c,near)); break
    if found:
        out+=1; print(f"[{r['draw_index']}]{' small' if small else ''} {r['slug']} {[f'{v:.{d}f}' for v,d in V]} {q['sentence'][:90]}")
        for c,near in found[:2]: print('    ',c[14:110].replace('\n',' '),'=>','; '.join(f"{z[1]} <{z[2].strip()[max(0,z[2].strip().find(z[1])-50):][:100]}>" for z in near[:3]))
print('matches',len(rows),'commands',tot,'claims with a candidate',out)
