"""Generate midterm receipts, including a capped non-crossing."""
from analyze import read, crossing, ROOT, gap
import json

def midterm():
    a=read('audit_s5')
    names=['uncut_B_s5','uncut_fresh_s5','carrier_fresh_s5']
    cells=[read(k) for k in names]
    b,f,c=map(crossing,cells)
    assert f and b is not None and 2*b<=f
    assert all(d['dev']==a['dev'] for d in cells)
    assert cells[-1]['heads']==a['carrier']
    last=cells[-1]
    peak=max(last['curve'],key=lambda row:row['D'])
    for d in cells:
        for row in d['curve']:
            assert abs((gap(row)-gap(d['base'])).mean()-row['D'])<1e-12
    summary=dict(uncut=[b,f],carrier_fresh=c,passed=bool(c),
        peak_D=peak['D'],peak_t=peak['t'],checks=len(last['curve']),
        last_t=last['curve'][-1]['t'],last_D=last['curve'][-1]['D'],
        before=a['probe']['raw']['gap'],after=a['joint']['carrier']['gap'],
        random=a['joint']['random']['gap'],heads=a['carrier'],random_heads=a['random'])
    out=json.dumps(summary,indent=2,allow_nan=False)+'\n'
    print(out)
    (ROOT/'midterm.json').write_text(out)
    if c:return
    lines=['# Chain reader heads','',
        'UNCONFIRMED. The fresh cut midterm failed. No three-seed comparison or interval is available.',
        'Seed 5 only. The uncut pair checks the setup. No same-cut ratio can be computed.',
        '', '| claim | seed | variant | control | result | artifact |','|---|---|---|---|---|---|']
    for n,d in zip(names,cells):
        value=d['T'] if d['T'] is not None else 'censored'
        lines.append(f"| headline | 5 | {n} | none | T {value} through {d['curve'][-1]['t']} | data/chain/{n}.json |")
    for k,v in [('uncut',summary['before']),('carrier',summary['after']),('random',summary['random'])]:
        lines.append(f"| B audit | 5 | {k} | none | gap {v} | data/chain/audit_s5.json |")
    lines.append(f"| reference | - | C at seed 5 with four selected heads | untrained model | gap {last['base']['gap']} | data/chain/carrier_fresh_s5.json |")
    lines.append(f"| midterm | 5 | fresh peak | none | {peak['D']} at {peak['t']} | data/midterm.json |")
    with (ROOT.parent/'proof-matrix.md').open('x') as file:
        print('\n'.join(lines),file=file)
if __name__=='__main__':midterm()
