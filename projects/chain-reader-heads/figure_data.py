"""Write JSON for the stopped-run threshold chart to stdout."""
import json
from analyze import ROOT, read, gap

report=json.loads((ROOT/'midterm.json').read_text())
assert not report['passed']
report.update(status='UNCONFIRMED',threshold=.10,curves=[])
for name,label in [('uncut_B','After B, all heads'),('uncut_fresh','Fresh, all heads'),
                   ('carrier_fresh','Fresh, four heads blocked')]:
    d=read(name+'_s5')
    pts=[]
    for row in d['curve']:
        assert abs((gap(row)-gap(d['base'])).mean()-row['D'])<1e-12
        pts.append(dict(t=row['t'],D=row['D']))
    report['curves'].append(dict(label=label,points=pts))
assert [len(c['points']) for c in report['curves']]==[8,19,76]
print(json.dumps(report,indent=2,allow_nan=False))
