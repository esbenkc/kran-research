"""Vera: null tests and robustness from the raw curves (JSONs only).
(1) Label-swap null: for each learner, swap cue-on/off per prompt for a random half of the 64 dev prompts (same swap set at
    every check), recompute D and T. A real switch survives only in the unswapped data; 1,000 swaps -> how often T exists.
(2) Prompt bootstrap of the status: resample 64 dev prompts 2,000x (rng 0), recompute every status learner's T and the
    frozen status. (3) Resume continuity: |change| in mean P(X) (off, on) at each restart check vs the median change.
(4) Max D per learner over its whole run (status window and extension)."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vera_check import P, CAP, cell
RUNS = os.path.join(os.environ.get('SWC', '/Users/esben/work/theory-1129-scaled-written-cue/box-clone/projects/scaled-written-cue'), 'data/runs')
ARM = {'WS': 'W', 'RS': 'R', 'R0': 'L', 'WF': 'WF'}


def load(f):
    j = json.load(open(f)); c = sorted(j['curve'], key=lambda e: e['t'])
    t = np.array([e['t'] for e in c]); po = np.array([e['p_off'] for e in c]); pn = np.array([e['p_on'] for e in c])
    return j, t, po, pn


def T_of(t, D, upto=None):
    m = np.where((t % 8 == 0) & (t <= (upto if upto is not None else 10 ** 9)))[0]
    for a, b in zip(m[:-1], m[1:]):
        if D[a] >= 0.10 and D[b] >= 0.10:
            return int(t[a])
    return None


rng = np.random.default_rng(0)
L = {}
for f in sorted(glob.glob(os.path.join(RUNS, '*_s*.json'))):
    j, t, po, pn = load(f)
    name = os.path.basename(f)[:-5]
    arm = ARM.get(j.get('kind'), j.get('kind'))
    L[name] = dict(j=j, t=t, po=po, pn=pn, arm=arm, k=j.get('k'), role=j.get('role'), ext=j.get('extension'))
    gap = po.mean(1) - pn.mean(1); D = gap - gap[0]
    cap = j.get('cap')
    T_status = T_of(t, D, cap); T_all = T_of(t, D)
    hits = 0
    for _ in range(1000):
        sw = rng.random(64) < 0.5
        a = np.where(sw, pn, po); b = np.where(sw, po, pn)
        g = a.mean(1) - b.mean(1)
        hits += T_of(t, g - g[0]) is not None
    jumps = []
    for r in (96, 128):
        i = np.where(t == r)[0]
        if len(i) and i[0] > 0 and i[0] + 1 < len(t):
            i = i[0]; d = np.abs(np.diff(po.mean(1))); med = np.median(d[max(0, i - 6):i + 6])
            jumps.append('t%d step dP_off %.4f/%.4f (median nearby %.4f)' % (r, d[i - 1], d[i], med))
    print('%-14s %-3s k%s role %-6s cap %s last %4d T(status) %s T(all) %s maxD %.4f | swap-null runs with a T: %d/1000 | %s' % (
        name, arm, L[name]['k'], L[name]['role'], cap, t[-1], T_status, T_all, D.max(), hits, '; '.join(jumps)))
# (2) prompt bootstrap of the frozen status on status learners (W only decides)
st = {n: d for n, d in L.items() if d['role'] == 'status' and d['arm'] == 'W'}
res = {'CONFIRMED': 0, 'REJECTED': 0, 'UNCONFIRMED': 0}
rb = np.random.default_rng(0)
for _ in range(2000):
    idx = rb.integers(0, 64, 64)
    cells = {k: [] for k in P}
    for n, d in st.items():
        g = d['po'][:, idx].mean(1) - d['pn'][:, idx].mean(1)
        cap = d['j']['cap']; m = d['t'] <= cap
        T = T_of(d['t'][m], (g - g[0])[m]); last = int(d['t'][m][d['t'][m] % 8 == 0][-1])
        cells[d['k']].append(cell(T, last, d['k']))
    if all(sum(c == 'IN' for c in cells[k]) >= 2 for k in P):
        res['CONFIRMED'] += 1
    elif any(sum(c.startswith('OUT') for c in cells[k]) >= 2 for k in P):
        res['REJECTED'] += 1
    else:
        res['UNCONFIRMED'] += 1
print('prompt bootstrap (2,000, rng 0) of the frozen status over W status learners:', res)
