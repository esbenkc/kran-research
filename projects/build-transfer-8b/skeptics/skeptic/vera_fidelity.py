"""Vera: onset sensitivity (readout points vs the trainer's dev_curve) and replay fidelity vs the parent dev_curve."""
import json, sys
P = sys.argv[1]
def onset(ts, gap):
    for i in range(len(ts) - 1):
        if gap[i] - gap[0] >= 0.10 and gap[i + 1] - gap[0] >= 0.10:
            return ts[i]
pts = {}
for l in open(f'{P}/data/readouts.jsonl'):
    d = json.loads(l)
    if d['kind'] == 'point':
        pts.setdefault(d['run'], {})[d['step']] = d
for run in sorted(pts):
    rc = json.load(open(f'{P}/data/runs/{run}.json'))['dev_curve']
    pc = json.load(open(f'{P}/data/parent_runs/{run}.json'))['dev_curve']
    o_dev = onset([x['step'] for x in rc], [x['gap'] for x in rc])
    o_par = onset([x['step'] for x in pc], [x['gap'] for x in pc])
    ts = sorted(pts[run]); o_pt = onset(ts, [pts[run][t]['S'] - pts[run][t]['G'] for t in ts])
    pm = {x['step']: x for x in pc}
    first = next((x['step'] for x in rc if x['step'] in pm and abs(x['gap'] - pm[x['step']]['gap']) > 1e-3), None)
    rm = {x['step']: x for x in rc}
    common = [t for t in ts if t in rm]
    dmax = max(abs((pts[run][t]['S'] - pts[run][t]['G']) - rm[t]['gap']) for t in common)
    print(f"{run[:9]:9s} onset readout-pts {o_pt} | replay dev_curve {o_dev} | parent dev_curve {o_par} | first replay-vs-parent gap diff>1e-3 at {first}"
          f" | final gap replay {rc[-1]['gap']:+.3f} parent {pc[-1]['gap']:+.3f} | max |gap_pts - gap_dev| {dmax:.4f} over {len(common)} common steps")
