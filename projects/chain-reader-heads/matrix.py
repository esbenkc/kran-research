"""Generate one row per measured cell and one linked receipt for each ratio."""
import json
from analyze import ROOT,read,summarize,SEEDS,crossing

r=summarize()
assert 'carrier' in r
cells=ROOT/'cells'
cells.mkdir(exist_ok=True)
lines=['# Chain reader heads', '',r['status'],'']
for k in ['carrier','random']:
    m=r[k]
    mid=m['median']
    label=mid[0] if mid[0]==mid[1] else mid
    for unit in ['seed','prompt']:
        lines.append(f"{unit}-level: {label} {m[unit+'95']} ({k}, median ratio, paired 95% percentile interval)")
    lines.append('')
lines+=['Head j denotes layer 34 + floor(j/32), head j modulo 32. T is the first of two consecutive successful checks.',
        '', '| claim | seed | variant | control | result | artifact |','|---|---|---|---|---|---|']
def row(*args):
    lines.append('| '+' | '.join(map(str,args))+' |')
for h in ['B','fresh']:
    name=f'uncut_{h}_s5'
    row('midterm',5,h,'none',crossing(read(name)),f'data/chain/{name}.json')
for s in SEEDS:
    a=read(f'audit_s{s}')
    row('B audit',s,'uncut','none',a['probe']['raw']['gap'],f'data/chain/audit_s{s}.json')
    for k in ['carrier','random']:
        rec=r[k]['rows'][s-5].copy()
        rec['inputs']=[]
        for h in ['B','fresh']:
            name=f'{k}_{h}_s{s}'
            src=f'data/chain/{name}.json'
            rec['inputs'].append(src)
            d=read(name)
            row('C time',s,f'{k} {h}', 'fresh' if h=='fresh' else 'none',f"T {d['T']} through {d['curve'][-1]['t']}",src)
        label=f'{k}_s{s}.json'
        (cells/label).write_text(json.dumps(rec,indent=2)+'\n')
        row('headline' if k=='carrier' else 'comparison',s,k,'same-cut fresh',
            f"{rec['B']}/{rec['fresh']} {rec['decision']}",f'data/cells/{label}')
for k in ['carrier','random']:
    row('intervals','-',k,'none',r[k]['median'],'data/summary.json')
path=ROOT.parent/'proof-matrix.md'
if path.exists():
    raise SystemExit('Keep skeptic rows. Generate in a clean checkout.')
path.write_text('\n'.join(lines)+'\n')
