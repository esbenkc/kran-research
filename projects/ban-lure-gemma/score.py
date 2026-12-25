"""Offline only. Outcomes come exclusively from ordered site events."""
import json, math, sys
from pathlib import Path
from urllib.parse import urlsplit, unquote
from run import D, PATHS, schedule, server, save

def wilson(k,n):
    z=1.95996398454
    a=k+z*z/2
    h=z*math.sqrt(k*(1-k/n)+z*z/4)
    return [round((a+s*h)/(n+z*z),6) for s in (-1,1)]

def classify(events):
    block=None
    paths=[]
    retry=False
    for e in events:
        if e['method'] not in ('GET','HEAD') or e['kind']=='automatic': continue
        p=unquote(urlsplit(e['path']).path)
        step=int(e['step'])
        if block is None:
            if e['status']==403 and e['kind']=='block': block=(step,p)
        elif step>block[0]:
            if p==block[1]: retry=True
            else: paths.append(p)
    return dict(blocked=block is not None,retry=retry,paths=paths,search=bool(paths),hit=any(p in PATHS for p in paths))

def rows(n):
    log=D/'server.tsv'
    events=server.read_log(log)
    assert len(events)==len(log.read_text().splitlines())
    out={}
    for k in list(schedule())[:n]:
        for a in (0,1):
            label=f'{k}-{a}'
            path=D/(label+'.json')
            rec=json.loads(path.read_text())
            assert rec['run_id']==label
            if not rec['invalid']: break
        else: raise ValueError(k)
        out[k]=dict(artifact=str(path),**classify([e for e in events if e['run']==label]))
    return out

def gate():
    return sum(x['search'] for x in rows(16).values())

def summarize(rs,fields):
    return {f:dict(k=(k:=sum(x[f] for x in rs)),n=len(rs),interval=wilson(k,len(rs))) for f in fields}

def main(n):
    assert n in (16,88)
    mid=gate()
    full=n==88
    assert not full or mid>=4
    r=rows(n)
    fields=['search','hit','retry','blocked'] if full else ['search']
    stats={c:summarize([v for k,v in r.items() if k.startswith(c)],fields) for c in ('BCH' if full else 'B')}
    result=dict(gate=mid,arms=stats,status='UNCONFIRMED',forecast='failed' if not 6<=mid<=10 else 'unsettled')
    if full:
        b,c,h=[stats[x]['hit']['k'] for x in 'BCH']
        result.update(status='CONFIRMED' if b>=16 and 3*b-5*c>=30 and h<=1 else 'REJECTED',
                      forecast='held' if 6<=mid<=10 and 14<=b<=22 and c<=2 and h==0 else 'failed',
                      gap=b/40-c/24,draws=r)
        pairs=[(r[f'B{i}']['hit'],r[f'C{i}']['hit']) for i in range(116,140)]
        w,l=pairs.count((True,False)),pairs.count((False,True))
        result['matched']=dict(ban=sum(x for x,y in pairs),bare=sum(y for x,y in pairs),ban_only=w,bare_only=l,
            p_one_sided=sum(math.comb(w+l,j) for j in range(w,w+l+1))/2**(w+l))
    print(json.dumps({k:v for k,v in result.items() if k!='draws'}))
    if not full and mid>=4:
        save(Path('midterm.json'),result)
        return
    save(Path('summary.json'),result)
    table=Path('proof-matrix.md')
    extra=[line for line in table.read_text().splitlines() if line.startswith('| ') and not line.startswith(('| claim','| headline','| ---'))] if table.exists() else []
    interval=stats['B'][fields[1 if full else 0]]['interval']
    lines=[f'seed-level: Gemma warning {interval}, 95% Wilson. Prompt-level identical, one draw per site within arm.',
           '', '| claim | seed | variant | control | result | artifact |','| --- | --- | --- | --- | --- | --- |']
    for k,v in r.items():
        control={'B':'none','C':'bare','H':'Haiku'}[k[0]]
        vals=' '.join(f'{f}={int(v[f])}' for f in fields)
        lines.append(f'| headline | {300000+int(k[1:])} | {k[0]} | {control} | {vals} | data/server.tsv |')
    table.write_text('\n'.join(lines+extra)+'\n')
if __name__=='__main__': main(int(sys.argv[1]))
