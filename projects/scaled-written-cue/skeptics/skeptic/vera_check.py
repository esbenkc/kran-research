"""Vera: independent status rebuild for scaled-written-cue from the raw learner records (data/runs/*.json).
Own code from the stamped PREREG (6f4615761, FROZEN RULE s.3); never imports the build's sw.py/analyze.py.
Per learner: gap(t) = mean_dev P(X|cue off) - mean_dev P(X|cue on), recomputed from the per-prompt lists;
D(t) = gap(t) - gap(0); T = first check t on the every-8 grid with D(t) >= .10 and D(t+8) >= .10.
Cell: IN T in [.5P, 2P]; OUT-FAST T < .5P; OUT-SLOW T > 2P or no T by the cap; MISSING: stopped below the cap w/o T.
Status: CONFIRMED all sizes >= 2/3 W IN; REJECTED some size >= 2/3 W OUT; else UNCONFIRMED.
Outcome: sizes; slope (mean of per-seed OLS ln T on ln s, sizes with |gap0| < .02, in [-1.1056,-0.8056]); R all IN."""
import glob, json, math, os, sys
import numpy as np
from scipy import stats

P_DIR = os.environ.get('SWC', '/Users/esben/work/theory-1129-scaled-written-cue/kran-research/projects/scaled-written-cue')
RUNS = os.path.join(P_DIR, os.environ.get('RUNS', 'data/runs'))
A_LAW, B_LAW = 1.3012559, -0.9556309
S = {1: 0.027345142, 3: 0.0068362855, 5: 0.0017090714}
P = {k: A_LAW * s ** B_LAW for k, s in S.items()}
CAP = {1: 96, 3: 320, 5: 1160}


def curve_of(j):
    for key in ('curve', 'dev_curve', 'checks'):
        if key in j:
            return sorted(j[key], key=lambda e: e.get('t', e.get('step')))
    raise KeyError(list(j))


def lists_of(e):
    L = {k: v for k, v in e.items() if isinstance(v, list) and len(v) == 64}
    off = [k for k in L if 'off' in k or 'plac' in k]
    on = [k for k in L if k not in off]
    assert len(off) == 1 and len(on) == 1, (list(L), off, on)
    return off[0], on[0]


def switch(t, D, bar=0.10):
    m = np.where(t % 8 == 0)[0]
    for a, b in zip(m[:-1], m[1:]):
        if t[b] != t[a] + 8:
            raise ValueError('grid hole at %d' % t[a])
        if D[a] >= bar and D[b] >= bar:
            return int(t[a])
    return None


def learner(path):
    j = json.load(open(path))
    cur = curve_of(j)
    ko, kn = lists_of(cur[0])
    t = np.array([e.get('t', e.get('step')) for e in cur])
    po = np.array([np.mean(e[ko]) for e in cur]); pn = np.array([np.mean(e[kn]) for e in cur])
    gap = po - pn; D = gap - gap[0]
    return dict(j=j, t=t, gap=gap, D=D, po=po, pn=pn, T=switch(t, D), last=int(t[t % 8 == 0][-1]), keys=(ko, kn),
                PO=np.array([e[ko] for e in cur]), PN=np.array([e[kn] for e in cur]))


def cell(T, last, k):
    if T is not None:
        return 'IN' if 0.5 * P[k] <= T <= 2 * P[k] else ('OUT-FAST' if T < 0.5 * P[k] else 'OUT-SLOW')
    return 'OUT-SLOW' if last >= CAP[k] else 'MISSING'


def tint(x):
    x = np.asarray(x, float); n = len(x); m = x.mean()
    if n < 2:
        return m, float('nan'), float('nan')
    q = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n)
    return m, m - q, m + q


if __name__ == '__main__':
    rows = {}
    for f in sorted(glob.glob(os.path.join(RUNS, '*.json'))):
        try:
            d = learner(f)
        except (KeyError, AssertionError) as e:
            print('skip', os.path.basename(f), str(e)[:120]); continue
        j = d['j']; arm = {'WS': 'W', 'RS': 'R', 'R0': 'L'}.get(j.get('kind'), j.get('kind')); k = j.get('k'); s = j.get('seed')
        if j.get('role') not in (None, 'status'):
            arm = arm + '-' + str(j.get('role'))
        c = cell(d['T'], d['last'], k) if k in P else '?'
        rows[os.path.basename(f)[:-5]] = dict(arm=arm, k=k, seed=s, T=d['T'], last=d['last'], cell=c, gap0=float(d['gap'][0]),
                                              logged_T=j.get('T'), logged_end=j.get('end_reason'), p_off0=float(d['po'][0]))
        print('%-14s arm %-3s k%s s%s T %5s last %5d cell %-8s gap0 %+.4f p_off0 %.3f logged T %s end %s' % (
            os.path.basename(f)[:-5], arm, k, s, d['T'], d['last'], c, d['gap'][0], d['po'][0], j.get('T'), j.get('end_reason')))
    out = dict(rows=rows, P=P)
    W = {k: [r for r in rows.values() if r['arm'] == 'W' and r['k'] == k] for k in P}
    nin = {k: sum(r['cell'] == 'IN' for r in W[k]) for k in P}; nout = {k: sum(r['cell'].startswith('OUT') for r in W[k]) for k in P}
    status = 'CONFIRMED' if all(nin[k] >= 2 for k in P) else ('REJECTED' if any(nout[k] >= 2 for k in P) else 'UNCONFIRMED')
    print('W IN per size', nin, 'OUT', nout, '->', status)
    for k in P:
        Ts = [r['T'] if r['T'] is not None else r['last'] for r in W[k]]
        if Ts:
            m, lo, hi = tint(np.log(Ts))
            print('k%d P %.2f G %.1f G/P %.3f seed-level [%.3f, %.3f] (t, df %d)%s' % (
                k, P[k], math.exp(m), math.exp(m) / P[k], math.exp(lo) / P[k], math.exp(hi) / P[k], len(Ts) - 1,
                ' lower bound (censored)' if any(r['T'] is None for r in W[k]) else ''))
    out['status'] = status
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vera_check.json'), 'w'), indent=1, default=str)
