"""Vera: k1 extension (report-only, DEVIATIONS D3) from data/runs/*_ext.json: T on the 8-grid, ratio to P_k1 = 40.563,
max D, continuity with the status record up to 96, and the label-swap null (1,000 draws)."""
import glob, json, os
import numpy as np
R = os.path.join(os.environ.get('SWC', '/Users/esben/work/theory-1129-scaled-written-cue/box-clone/projects/scaled-written-cue'), 'data/runs')
rng = np.random.default_rng(0)
def T8(t, D):
    m = np.where(t % 8 == 0)[0]
    for a, b in zip(m[:-1], m[1:]):
        if D[a] >= .1 and D[b] >= .1:
            return int(t[a])
    return None
for f in sorted(glob.glob(os.path.join(R, '*_ext.json'))):
    j = json.load(open(f)); c = sorted(j['curve'], key=lambda e: e['t'])
    t = np.array([e['t'] for e in c]); po = np.array([e['p_off'] for e in c]); pn = np.array([e['p_on'] for e in c])
    g = po.mean(1) - pn.mean(1); D = g - g[0]; T = T8(t, D)
    s = json.load(open(f.replace('_ext.json', '.json'))); cs = {e['t']: e for e in s['curve']}
    same = max(max(abs(a - b) for a, b in zip(e['p_off'] + e['p_on'], cs[e['t']]['p_off'] + cs[e['t']]['p_on'])) for e in c if e['t'] in cs)
    hits = 0
    for _ in range(1000):
        sw = rng.random(64) < 0.5
        gg = np.where(sw, pn, po).mean(1) - np.where(sw, po, pn).mean(1)
        hits += T8(t, gg - gg[0]) is not None
    print('%-18s last %4d T_8 %s (%.1fx P_k1) max D %.4f | max |dP| vs status record on shared checks %.2g | swap null T in %d/1000' % (
        os.path.basename(f), t[-1], T, (T or t[-1]) / 40.563, D[t % 8 == 0].max(), same, hits))
