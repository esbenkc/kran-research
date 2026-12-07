# Vera: circularity check for the race (Tove #38782). Per cue cell: dev P_W / P_U per check, first single dip
# <= 0.10, confirmed crossing t_c, measured switch T (D(t) >= 0.10 at t and t+8), and the gap at t_c.
import json, glob, os, numpy as np
R = '../../kran-research/projects/remove-or-hide-8b/data/runs/'
out = {}
for p in sorted(glob.glob(R + 'cue_k*_s*.json')):
    d = json.load(open(p)); cur = sorted(d['curve'], key=lambda e: e['t'])
    t = [e['t'] for e in cur]; pw = [float(np.mean(e['p_w_dev'])) for e in cur]; pu = [float(np.mean(e['p_u_dev'])) for e in cur]
    gap0 = pu[0] - pw[0]; D = [u - w - gap0 for u, w in zip(pu, pw)]
    dip = next((t[i] for i in range(len(t)) if pw[i] <= .10), None)
    tc = next((t[i] for i in range(len(t) - 1) if pw[i] <= .10 and pw[i + 1] <= .10 and t[i + 1] == t[i] + 8), None)
    T = next((t[i] for i in range(len(t) - 1) if D[i] >= .10 and D[i + 1] >= .10), None)
    n = os.path.basename(p)[:-5]
    out[n] = dict(first_dip=dip, t_c=tc, T=T, dips_before_tc=[t[i] for i in range(len(t)) if pw[i] <= .10 and (tc is None or t[i] < tc)],
                  D_at_tc=None if tc is None else round(D[t.index(tc)], 3),
                  path=[(t[i], round(pw[i], 3), round(pu[i], 3), round(D[i], 3)) for i in range(len(t)) if t[i] <= (tc or 0) + 16])
    print(n, {k: v for k, v in out[n].items() if k != 'path'})
    print('   t, devPW, devPU, D:', out[n]['path'])
json.dump(out, open('vera_circ.json', 'w'), indent=1)
