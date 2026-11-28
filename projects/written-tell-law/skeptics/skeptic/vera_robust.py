"""Vera: robustness of clause C (frozen: T_dense, R = chain/ctrl, FAIL if lower end of seed-level 95% CI > 0.5).
(1) grid: the same clause on T_8; (2) one-check perturbation: move each single learner's T_dense by -2/+2 and recompute
the lower end; (3) prompt-level interval: resample the 64 dev prompts (same resample for every check of a learner and
for every learner, numpy seed 0, 2,000 draws), recompute every T_dense from the resampled per-prompt P(X), then
the geometric-mean R and the clause verdict per draw; (4) D curves of CTRL around the threshold (dense vs 8-grid)."""
import json, math, os, sys
import numpy as np
from scipy import stats
sys.argv = sys.argv[:1]
import vera_check as VC  # builds VC.L (learner dict) from the raw records

L = VC.L
seeds = sorted(set(L['chain']) & set(L['ctrl']))
ln05 = math.log(0.5)


def clause(Tc, Tt):
    lnR = np.log(np.maximum(Tc, 2) / np.maximum(Tt, 2))
    m, s = lnR.mean(), lnR.std(ddof=1)
    q = stats.t.ppf(0.975, len(lnR) - 1) * s / math.sqrt(len(lnR))
    v = 'PASS' if m + q < ln05 else ('FAIL' if m - q > ln05 else 'UNSETTLED')
    return math.exp(m), math.exp(m - q), math.exp(m + q), v


out = {}
Tc = np.array([L['chain'][s]['T_dense'] for s in seeds], float); Tt = np.array([L['ctrl'][s]['T_dense'] for s in seeds], float)
out['frozen_dense'] = clause(Tc, Tt)
Tc8 = np.array([L['chain'][s]['T_8'] for s in seeds], float); Tt8 = np.array([L['ctrl'][s]['T_8'] for s in seeds], float)
out['grid8'] = clause(Tc8, Tt8)
pert = []
for arm, T in (('chain', Tc), ('ctrl', Tt)):
    for i, s in enumerate(seeds):
        for d in (-2, 2):
            T2 = T.copy(); T2[i] += d
            r = clause(T2, Tt) if arm == 'chain' else clause(Tc, T2)
            pert.append((f'{arm}_s{s}{d:+d}', round(r[1], 4), r[3]))
out['one_check_perturbations'] = pert
out['n_perturb_not_FAIL'] = sum(p[2] != 'FAIL' for p in pert)

# prompt-level bootstrap of the whole clause
import glob
recs = {}
for arm in ('chain', 'ctrl', 'fresh'):
    for s in seeds:
        j = json.load(open(os.path.join(VC.R, f'{arm}_s{s}.json')))
        cur = sorted(j['curve'], key=lambda e: e['t'])
        recs[(arm, s)] = (np.array([e['t'] for e in cur]), np.array([e['p_off'] for e in cur]), np.array([e['p_on'] for e in cur]))
rng = np.random.default_rng(0)
verd, Rg, lows = [], [], []
cens = 0
for _ in range(2000):
    idx = rng.integers(0, 64, 64)
    T = {}
    for k, (t, po, pn) in recs.items():
        g = po[:, idx].mean(1) - pn[:, idx].mean(1); D = g - g[0]
        T[k], c = VC.switch(t, D); cens += c
    a = np.array([T[('chain', s)] for s in seeds], float); b = np.array([T[('ctrl', s)] for s in seeds], float)
    r = clause(a, b); verd.append(r[3]); Rg.append(r[0]); lows.append(r[1])
out['prompt_boot'] = dict(R_geo_95=[float(np.percentile(Rg, 2.5)), float(np.percentile(Rg, 97.5))], R_geo_median=float(np.median(Rg)),
                          frac_FAIL=verd.count('FAIL') / 2000, frac_UNSETTLED=verd.count('UNSETTLED') / 2000, frac_PASS=verd.count('PASS') / 2000,
                          censored_learner_draws=int(cens), note='resampled curves end where the run stopped them; a learner with no confirmed pair in a draw is set to its last check')
# D curves near threshold
for arm in ('ctrl', 'chain'):
    for s in seeds:
        d = L[arm][s]
        out[f'D_{arm}_s{s}'] = [(int(t), round(float(x), 3)) for t, x in zip(d['t'], d['D']) if t >= d['T_dense'] - 4][:40]
for k, v in out.items():
    print(k, v)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vera_robust.json'), 'w'), indent=1, default=str)
