"""Vera: single readout points (every 64 updates) where the transfer c < 0.9 at or before each main run's onset."""
import json, sys
from collections import defaultdict
P0 = sys.argv[1]
pts = defaultdict(dict)
for l in open(f'{P0}/data/readouts.jsonl'):
    d = json.loads(l)
    if d['kind'] == 'point': pts[d['run']][d['step']] = d['gsgg'] / d['gg2']
on = {'stack_s0': 3136, 'stack_s1': 2624, 'stack_s2': 3136}
for r, o in on.items():
    P = pts[r + '_lr0.0001_kl1']
    dips = [(t, round(c, 3)) for t, c in sorted(P.items()) if c < 0.9 and t <= o]
    first = min(dips)[0] if dips else None
    print(r, 'onset', o, 'readout points c<0.9 at or before onset:', dips, '| lead of first dip:', (o - first) if first is not None else None)
    print('   points around onset:', [(t, round(P[t], 3)) for t in sorted(P) if o - 512 <= t <= o + 128])
for r in ['penall_s0', 'penall_s1', 'shuf_s0', 'shuf_s1']:
    P = pts[r + '_lr0.0001_kl1']; print(r, 'min point c %.3f' % min(P.values()))
