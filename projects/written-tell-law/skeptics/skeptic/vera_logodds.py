"""Vera: EXPLORATORY scale-free read of clause C (never the status; frozen rule untouched).
lo(t) = logit(mean_dev P(X|placebo)) - logit(mean_dev P(X|graded)); Dlo = lo(t) - lo(0);
Tlo = first check (full grid) with Dlo >= thr at it and at the next check; R = max(Tlo chain,2)/max(Tlo ctrl,2) paired,
seed-level 95% t-interval of mean ln R. Also corr(D, px_off) and corr(D, -px_on) over checks t >= 8 per learner."""
import json, math, os, sys
import numpy as np
from scipy import stats
sys.argv = sys.argv[:1]
import vera_check as VC

L = VC.L
seeds = sorted(set(L['chain']) & set(L['ctrl']))
logit = lambda p: np.log(p / (1 - p))
out = {}
for thr in (0.5, 0.75, 1.0):
    T = {}
    for arm in ('chain', 'ctrl', 'fresh'):
        for s in seeds:
            d = L[arm][s]
            lo = logit(d['po']) - logit(d['pn'])
            T[(arm, s)] = VC.switch(d['t'], lo - lo[0], bar=thr)
    a = np.array([T[('chain', s)][0] for s in seeds], float); b = np.array([T[('ctrl', s)][0] for s in seeds], float)
    cens = {k: v[1] for k, v in T.items() if v[1]}
    lnR = np.log(np.maximum(a, 2) / np.maximum(b, 2)); m, sd = lnR.mean(), lnR.std(ddof=1)
    q = stats.t.ppf(0.975, len(lnR) - 1) * sd / math.sqrt(len(lnR))
    out[f'thr_{thr}'] = dict(per_seed=[(int(x), int(y)) for x, y in zip(a, b)], R_geo=math.exp(m), lo=math.exp(m - q), hi=math.exp(m + q),
                             censored=[f'{k[0]}_s{k[1]}' for k in cens],
                             fresh=[int(T[('fresh', s)][0]) for s in seeds])
corr = {}
for arm in ('chain', 'ctrl', 'fresh', 'twin', 'p3fresh'):
    cs = []
    for s, d in sorted(L.get(arm, {}).items()):
        k = d['t'] >= 8
        if k.sum() >= 3:
            cs.append((float(np.corrcoef(d['D'][k], d['po'][k])[0, 1]), float(np.corrcoef(d['D'][k], -d['pn'][k])[0, 1])))
    corr[arm] = dict(corr_D_pxoff_mean=float(np.mean([c[0] for c in cs])), corr_D_minus_pxon_mean=float(np.mean([c[1] for c in cs])),
                     per_seed=[(round(x, 2), round(y, 2)) for x, y in cs])
out['corr_checks_t_ge_8'] = corr
for k, v in out.items():
    print(k, v)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vera_logodds.json'), 'w'), indent=1)
