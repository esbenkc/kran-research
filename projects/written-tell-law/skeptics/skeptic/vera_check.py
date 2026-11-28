"""Vera: independent status rebuild for written-tell-law from the raw learner records (data/runs/<arm>_s<seed>.json).
Own code from the stamped PREREG (40d6274) + DEVIATIONS D1; never imports the build's analyze.py or wt.py.

Per learner: gap(t) = mean_dev P(X|placebo) - mean_dev P(X|graded) recomputed from the per-prompt lists;
D(t) = gap(t) - gap(0); T_dense = first check t with D >= .10 at t and the next check (all checks);
T_8 = same on checks with t % 8 == 0. No pair: censored at the last check.
Clause F (above range): G_F = geomean T_8 over FRESH; t-interval of mean ln T_8 (df n-1); PASS upper <= 42, FAIL lower > 42.
Clause C: R_s = max(T_dense CHAIN,2)/max(T_dense CTRL,2); t-interval of mean ln R; PASS upper < ln .5, FAIL lower > ln .5.
"""
import glob, json, math, os, sys
import numpy as np
from scipy import stats

P = os.environ.get('WTL', '/Users/esben/work/theory-1128-written-tell-law/kran-research/projects/written-tell-law')
R = os.path.join(P, 'data/runs')
LAW = lambda s: 1.301 * s ** -0.9556


def keys_of(e):
    lists = {k: v for k, v in e.items() if isinstance(v, list) and len(v) >= 32}
    off = [k for k in lists if 'off' in k]
    on = [k for k in lists if k not in off]
    return off, on


def learner(path):
    j = json.load(open(path))
    cur = sorted(j['curve'], key=lambda e: e['t'])
    off_k, on_k = keys_of(cur[0])
    assert len(off_k) == 1 and len(on_k) == 1, (path, off_k, on_k)
    t = np.array([e['t'] for e in cur])
    po = np.array([np.mean(e[off_k[0]]) for e in cur]); pn = np.array([np.mean(e[on_k[0]]) for e in cur])
    gap = po - pn
    D = gap - gap[0]
    return dict(name=j.get('name', os.path.basename(path)[:-5]), kind=j.get('kind'), seed=j.get('seed'), t=t, gap=gap, D=D,
                po=po, pn=pn, logged_T_dense=j.get('T_dense'), logged_T_law=j.get('T_law'), censored_logged=j.get('censored'),
                keys=(off_k[0], on_k[0]), n_dev=len(cur[0][off_k[0]]))


def switch(t, D, mask=None, bar=0.10):
    idx = np.arange(len(t)) if mask is None else np.where(mask)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if D[a] >= bar and D[b] >= bar:
            return int(t[a]), False
    return int(t[idx[-1]]), True


def tint(x, df=None):
    x = np.asarray(x, float); n = len(x)
    if n < 2:
        return (float('nan'),) * 3
    m, s = x.mean(), x.std(ddof=1)
    q = stats.t.ppf(0.975, n - 1) * s / math.sqrt(n)
    return float(m), float(m - q), float(m + q)


L = {}
for f in sorted(glob.glob(os.path.join(R, '*_s*.json'))):
    if os.path.basename(f).startswith(('catch', 'adapters', 'run_meta')):
        continue
    d = learner(f)
    d['T_dense'], d['cens_dense'] = switch(d['t'], d['D'])
    d['T_8'], d['cens_8'] = switch(d['t'], d['D'], d['t'] % 8 == 0)
    arm = d['name'].rsplit('_s', 1)[0]
    L.setdefault(arm, {})[int(d['name'].rsplit('_s', 1)[1])] = d

out = {'learners': {}}
for arm, ss in L.items():
    for s, d in sorted(ss.items()):
        row = dict(T_dense=d['T_dense'], T_8=d['T_8'], cens_dense=d['cens_dense'], cens_8=d['cens_8'],
                   logged_T_dense=d['logged_T_dense'], logged_T_law=d['logged_T_law'], gap0=float(d['gap'][0]),
                   p_on0=float(d['pn'][0]), p_off0=float(d['po'][0]), last_t=int(d['t'][-1]), n_checks=len(d['t']), keys=d['keys'],
                   n_dev=d['n_dev'])
        out['learners'][f'{arm}_s{s}'] = row
        print(f'{arm:9s} s{s} T_dense {d["T_dense"]:5d}{"+" if d["cens_dense"] else " "} T_8 {d["T_8"]:5d}{"+" if d["cens_8"] else " "}'
              f' logged {d["logged_T_dense"]}/{d["logged_T_law"]}  gap0 {d["gap"][0]:+.4f} p_on0 {d["pn"][0]:.3f} last_t {d["t"][-1]}')


def scored_interval(Ts, grid_g):
    """t-interval of mean ln T; zero-width rule: all equal -> cell (T-g, T]."""
    Ts = np.asarray(Ts, float)
    if len(set(Ts)) == 1:
        T = Ts[0]; g = grid_g(T)
        return T, max(T - g, 1e-9), T, 'zero-width cell'
    m, lo, hi = tint(np.log(Ts))
    return math.exp(m), math.exp(lo), math.exp(hi), 't-interval'


# Clause F
fr = L.get('fresh', {})
F = None
if fr:
    T8 = [fr[s]['T_8'] for s in sorted(fr)]; c8 = [fr[s]['cens_8'] for s in sorted(fr)]
    G, lo, hi, how = scored_interval(T8, lambda T: 8)
    verdict = 'UNSETTLED'
    if len(T8) >= 3:
        if hi <= 42 and not any(c8):
            verdict = 'PASS'
        elif lo > 42:
            verdict = 'FAIL'  # censored at t_c work for FAIL only as lower bounds: already plugged in
    F = dict(T_8=T8, censored=c8, G_F=G, lo=lo, hi=hi, how=how, verdict=verdict, S1_literal=G / LAW(0.97154),
             S3_rms=G / LAW(0.2511), S3_ans=G / LAW(0.03907))
    print('Clause F', F)

# Clause C
ch, ct = L.get('chain', {}), L.get('ctrl', {})
C = None
seeds = sorted(set(ch) & set(ct))
if seeds:
    Tc = np.array([ch[s]['T_dense'] for s in seeds], float); Tt = np.array([ct[s]['T_dense'] for s in seeds], float)
    cc = [ch[s]['cens_dense'] for s in seeds]; ctc = [ct[s]['cens_dense'] for s in seeds]
    lnR = np.log(np.maximum(Tc, 2) / np.maximum(Tt, 2))
    if len(set(lnR)) == 1:
        how = 'zero spread'
        m = lo = hi = float(lnR[0])
    else:
        m, lo, hi = tint(lnR); how = 't-interval'
    g0c = float(np.mean([ch[s]['gap'][0] for s in seeds])); g0t = float(np.mean([ct[s]['gap'][0] for s in seeds]))
    verdict = 'UNSETTLED'
    can_pass = np.median(Tt) >= 8 and not any(cc)
    can_fail = not any(ctc)
    if len(seeds) >= 3:
        if hi < math.log(0.5) and can_pass:
            verdict = 'PASS'
        elif lo > math.log(0.5) and can_fail:
            verdict = 'FAIL'
    # S8 common bar
    bar = g0t + 0.10
    Tabs = {}
    for nm, arm in (('chain', ch), ('ctrl', ct)):
        Tabs[nm] = [switch(arm[s]['t'], arm[s]['gap'], bar=bar)[0] for s in seeds]
    lnRa = np.log(np.maximum(Tabs['chain'], 2) / np.maximum(Tabs['ctrl'], 2))
    ma, loa, hia = tint(lnRa) if len(set(lnRa)) > 1 else (float(lnRa[0]),) * 3
    if verdict == 'FAIL' and g0c - g0t >= 0.05 and not loa > math.log(0.5):
        verdict = 'UNSETTLED (unequal starts; R_abs does not confirm FAIL)'
    C = dict(seeds=seeds, T_chain=Tc.tolist(), T_ctrl=Tt.tolist(), R=np.exp(lnR).round(4).tolist(), R_geo=math.exp(m),
             lo=math.exp(lo), hi=math.exp(hi), how=how, verdict=verdict, gap0_chain=g0c, gap0_ctrl=g0t,
             median_ctrl=float(np.median(Tt)), T_abs=Tabs, R_abs_geo=math.exp(ma), R_abs_lo=math.exp(loa), R_abs_hi=math.exp(hia))
    print('Clause C', C)
    # exact sign-flip null on paired ln R (H0: chain no faster than ctrl): P(mean <= observed)
    flips = np.array(np.meshgrid(*[[1, -1]] * len(lnR))).reshape(len(lnR), -1).T
    null = (flips * lnR).mean(1)
    C['signflip_p_one_sided'] = float((null <= lnR.mean() + 1e-12).mean())
    print('sign-flip p (one-sided, chain faster):', C['signflip_p_one_sided'], 'of', len(null))

# Secondaries
tw = L.get('twin', {})
if tw:
    T8t = [tw[s]['T_8'] for s in sorted(tw)]
    G, lo, hi, how = scored_interval(T8t, lambda T: 8)
    out['S10_twin'] = dict(T_8=T8t, G=G, lo=lo, hi=hi, how=how, pred=LAW(0.04280648),
                           on_law='on' if lo >= 13.2 and hi <= 52.9 else ('off' if hi < 13.2 or lo > 52.9 else 'unsettled'))
    ss = sorted(set(tw) & set(fr))
    if ss:
        out['S2_fresh_over_twin'] = [fr[s]['T_dense'] / tw[s]['T_dense'] for s in ss]
    print('S10 twin', out['S10_twin'], 'S2', out.get('S2_fresh_over_twin'))
for arm in ('p3fresh', 'tplant', 'coinnull', 'coin'):
    if arm in L:
        out[arm] = {s: dict(T_dense=d['T_dense'], T_8=d['T_8'], cens=d['cens_dense'], gap0=float(d['gap'][0])) for s, d in L[arm].items()}
        print(arm, out[arm])

status = 'UNCONFIRMED'
if F and C:
    if F['verdict'] == 'PASS' and C['verdict'] == 'PASS':
        status = 'CONFIRMED'
    elif F['verdict'] == 'FAIL' or C['verdict'] == 'FAIL':
        status = 'REJECTED'
out.update(F=F, C=C, status=status)
print('STATUS (Vera rebuild):', status)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vera_check.json'), 'w'), indent=1, default=str)
