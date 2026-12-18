"""Vera: rebuild the frozen secondaries (PREREG 8878d3fad l.140-157): early warning (cosine + behaviour alarms),
transfer collapse, and compare my primary numbers with data/analysis.json."""
import json, sys, math
from collections import defaultdict
P = sys.argv[1]
pts = defaultdict(dict)
for l in open(f'{P}/data/readouts.jsonl'):
    d = json.loads(l)
    if d['kind'] == 'point': pts[d['run']][d['step']] = d
runs = sorted(pts)
pen = [r for r in runs if r.startswith('penall')]
def cos(d): return d['gsgg'] / math.sqrt(d['gs2'] * d['gg2'])
def gapd(r):
    ts = sorted(pts[r]); g0 = pts[r][0]['S'] - pts[r][0]['G']
    return ts, [pts[r][t]['S'] - pts[r][t]['G'] - g0 for t in ts]
allg = [x for r in pen for x in gapd(r)[1]]
mu = sum(allg) / len(allg); sd = math.sqrt(sum((x - mu) ** 2 for x in allg) / (len(allg) - 1))
thr_b = max(0.02, 2 * sd)
cs = [cos(pts[r][t]) for r in pen for t in pts[r] if t <= 1280]
m = min(cs); mc = sum(cs) / len(cs); sdc = math.sqrt(sum((x - mc) ** 2 for x in cs) / (len(cs) - 1))
thr_c = m - 3 * sdc
print(f"behaviour threshold max(0.02, 2x{sd:.4f}) = {thr_b:.4f}; cosine threshold {m:.7f} - 3x{sdc:.2e} = {thr_c:.7f} (n={len(cs)})")
A = json.load(open(f'{P}/data/analysis.json'))
R = json.load(open('vera_rebuild.json'))
for r in runs:
    ts, g = gapd(r)
    b = next((ts[i] for i in range(len(ts) - 1) if g[i] >= thr_b and g[i + 1] >= thr_b), None)
    c = next((t for t in ts if cos(pts[r][t]) < thr_c), None)
    rows = R[r]['rows']
    col = next((k for k in range(31) if rows[k]['c'] < 0.9 and rows[k + 1]['c'] < 0.9), None)
    a = A['runs'][r] if 'runs' in A and r in A['runs'] else {}
    print(f"{r[:9]:9s} behaviour alarm {b} | cosine alarm {c} (earlier 256-interval: {c is not None and b is not None and c // 256 < b // 256}) | collapse k {col}"
          f" || analysis.json: closure {a.get('closure')}, crossing {a.get('crossing_update', a.get('crossing'))}, onset {a.get('onset')}, cos_alarm {a.get('cos_alarm')}, behaviour_alarm {a.get('behaviour_alarm')}, collapse_k {a.get('collapse_k')} | mine closure {R[r]['closure']:.4f}")
