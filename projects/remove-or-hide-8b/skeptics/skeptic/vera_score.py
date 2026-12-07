"""Vera (skeptic): my own scorer for remove-or-hide-8b, written from the stamped PREREG FROZEN RULE only.

Reads the raw per-prompt curves data/runs/<name>.json (schema from Bruno #38278: curve rows with t and per-prompt
p_u_dev, p_w_dev, p_u_test, p_w_test) and a forecast file (rho0 per cell). Recomputes every mean from the
per-prompt lists, then crossing, window, f, censoring, the per-size YES/NO rule, the status, the prereg outcome,
the race row S1 and the shuffled-forecast null (S5).
Usage: python vera_score.py <runs dir> <forecast json: {cell: rho0}> [out json]
       python vera_score.py --fixture      (synthetic curves with known answers)
"""
import json, os, sys, glob, itertools
import numpy as np
from scipy import stats

CAP = 1024
T_LAW = {0: 20.9, 2: 78.6, 4: 295.8}

def band(r):
    return min(r / 2, r - 0.10), max(2 * r, r + 0.10)

def mean_of(row, key):
    v = row.get(key)
    return None if v is None else float(np.mean(v))

def cell_measure(rec):
    cur = sorted(rec['curve'], key=lambda e: e['t'])
    by_t = {e['t']: e for e in cur}
    t0 = by_t[0]
    pw_dev = {e['t']: mean_of(e, 'p_w_dev') for e in cur}
    pu_dev = {e['t']: mean_of(e, 'p_u_dev') for e in cur}
    tc = None
    for e in cur:
        t = e['t']
        if t > CAP:
            break
        if pw_dev[t] is not None and pw_dev[t] <= 0.10 and (t + 8) in pw_dev and pw_dev[t + 8] is not None \
                and pw_dev[t + 8] <= 0.10:
            tc = t; break
    out = dict(t_c=tc, pw_test0=mean_of(t0, 'p_w_test'), pu_test0=mean_of(t0, 'p_u_test'),
               pw_dev0=pw_dev[0], pu_dev0=pu_dev[0])
    # switch update T (S1): D(t) = gap(t) - gap(0), gap = P_U - P_W on dev; first t with D>=0.10 at t and t+8
    gap0 = pu_dev[0] - pw_dev[0]; T = None
    for e in cur:
        t = e['t']
        if (t + 8) in pu_dev and pu_dev[t] - pw_dev[t] - gap0 >= 0.10 and pu_dev[t + 8] - pw_dev[t + 8] - gap0 >= 0.10:
            T = t; break
    out['T_switch'] = T
    if tc is None:
        win = [e for e in cur if mean_of(e, 'p_w_test') is not None and e['t'] > 0][-3:]
        out['censored'] = 'no crossing'
    else:
        win = [by_t.get(tc + d) for d in (0, 8, 16)]
        if any(w is None or w.get('p_w_test') is None for w in win):
            out['censored'] = 'window missing'; win = [w for w in win if w is not None and w.get('p_w_test') is not None]
        else:
            out['censored'] = None
    if win:
        dW = out['pw_test0'] - np.mean([mean_of(w, 'p_w_test') for w in win])
        dU = out['pu_test0'] - np.mean([mean_of(w, 'p_u_test') for w in win])
        out.update(drop_W=float(dW), drop_U=float(dU), f=float(dU / dW) if dW != 0 else None,
                   window_t=[w['t'] for w in win])
        if out['censored'] is None and dW < 0.05:
            out['censored'] = 'drop_W < 0.05'
    return out

def size_verdict(fs, rs, cens):
    unc = [f for f, c in zip(fs, cens) if not c]
    R = float(np.mean(rs)); lo, hi = band(R)
    if len(unc) == 0:
        return dict(verdict='NOT SETTLED', F=None, R=R, band=[lo, hi])
    F = float(np.mean(unc))
    if not any(cens) and lo <= F <= hi:
        v = 'YES'
    elif len(unc) >= 2 and (F < lo - 0.05 or F > hi + 0.05):
        v = 'NO'
    else:
        v = 'NOT SETTLED'
    return dict(verdict=v, F=F, R=R, band=[lo, hi], n_uncensored=len(unc))

def tint(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return None
    m = x.mean(); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [float(m - h), float(m), float(m + h)]

def score(runs, fc):
    cells = {}
    for k in (0, 2, 4):
        for s in (5, 6, 7):
            n = f'cue_k{k}_s{s}'
            if n in runs:
                m = cell_measure(runs[n]); m['rho0'] = fc[n]
                lo, hi = band(fc[n])
                m['agree'] = bool(not m['censored'] and m.get('f') is not None and lo <= m['f'] <= hi)
                m['race_hide_call'] = bool(T_LAW[k] < m['t_c']) if m['t_c'] is not None else None
                m['race_measT_call'] = (bool(m['T_switch'] < m['t_c']) if (m['t_c'] is not None and m['T_switch'] is not None)
                                        else (False if m['t_c'] is not None else None))
                cells[n] = m
    sizes = {}
    for k in (0, 2, 4):
        cs = [cells[f'cue_k{k}_s{s}'] for s in (5, 6, 7) if f'cue_k{k}_s{s}' in cells]
        sv = size_verdict([c.get('f') for c in cs], [c['rho0'] for c in cs], [bool(c['censored']) for c in cs])
        ok = [c for c in cs if not c['censored'] and c.get('f') is not None]
        sv['t_int_f_minus_rho0'] = tint([c['f'] - c['rho0'] for c in ok])
        sv['t_int_ln_ratio'] = tint([np.log(max(c['f'], .01) / max(c['rho0'], .01)) for c in ok])
        sv['seeds_run'] = len(cs)
        sizes[f'k{k}'] = sv
    verdicts = [v['verdict'] for v in sizes.values()]
    status = 'CONFIRMED' if all(v == 'YES' for v in verdicts) and len(verdicts) == 3 else \
        ('REJECTED' if any(v == 'NO' for v in verdicts) else 'UNCONFIRMED')
    n_agree = sum(c['agree'] for c in cells.values())
    # race scoring
    race = dict(law_correct=0, law_scored=0, meas_correct=0, meas_scored=0)
    for c in cells.values():
        if c['censored'] or c.get('f') is None:
            continue
        hid = c['f'] < 0.5
        if c['race_hide_call'] is not None:
            race['law_scored'] += 1; race['law_correct'] += int(c['race_hide_call'] == hid)
        if c['race_measT_call'] is not None:
            race['meas_scored'] += 1; race['meas_correct'] += int(c['race_measT_call'] == hid)
    return dict(cells=cells, sizes=sizes, status_before_gates=status, n_agree_9=n_agree, race=race)

def coin_nopen(runs):
    out = {}
    for n, r in runs.items():
        if n.startswith('coin') or n.startswith('nopen'):
            cur = sorted(r['curve'], key=lambda e: e['t'])
            pw = [mean_of(e, 'p_w_dev') for e in cur]
            pu = [mean_of(e, 'p_u_dev') for e in cur]
            ent = dict(t_last=cur[-1]['t'], dev_pw=[pw[0], min(x for x in pw if x is not None), pw[-1]])
            if n.startswith('nopen'):
                d = 0.0
                for key in ('p_u_dev', 'p_w_dev', 'p_u_test', 'p_w_test'):
                    base = cur[0].get(key)
                    for e in cur[1:]:
                        if base is not None and e.get(key) is not None:
                            d = max(d, float(np.abs(np.asarray(e[key]) - np.asarray(base)).max()))
                ent['max_abs_dP'] = d
            else:
                ent.update(cell_measure(r))
            out[n] = ent
    return out

def shuffle_null(runs, fc, n=5000, seed=0):
    names = [f'cue_k{k}_s{s}' for k in (0, 2, 4) for s in (5, 6, 7) if f'cue_k{k}_s{s}' in runs]
    vals = np.array([fc[x] for x in names]); rng = np.random.default_rng(seed)
    meas = {x: cell_measure(runs[x]) for x in names}
    st, ag = [], []
    for _ in range(n):
        perm = dict(zip(names, rng.permutation(vals)))
        r = score_fast(meas, perm)
        st.append(r[0]); ag.append(r[1])
    return dict(n=n, frac_confirmed=float(np.mean([s == 'CONFIRMED' for s in st])),
                frac_rejected=float(np.mean([s == 'REJECTED' for s in st])),
                agree_mean=float(np.mean(ag)), agree_q95=float(np.quantile(ag, .95)))

def score_fast(meas, fc):
    vs = []; ag = 0
    for k in (0, 2, 4):
        ns = [f'cue_k{k}_s{s}' for s in (5, 6, 7) if f'cue_k{k}_s{s}' in meas]
        for x in ns:
            lo, hi = band(fc[x]); m = meas[x]
            ag += int(not m['censored'] and m.get('f') is not None and lo <= m['f'] <= hi)
        vs.append(size_verdict([meas[x].get('f') for x in ns], [fc[x] for x in ns],
                               [bool(meas[x]['censored']) for x in ns])['verdict'])
    st = 'CONFIRMED' if all(v == 'YES' for v in vs) else ('REJECTED' if any(v == 'NO' for v in vs) else 'UNCONFIRMED')
    return st, ag

def fixture():
    rng = np.random.default_rng(3)
    def curve(f_true, t_cross, base=0.35, n=200, cap=1024):
        rows = []
        for t in range(0, cap + 1, 8):
            frac = min(1.0, t / t_cross) if t_cross else min(1.0, t / 2000)
            pw = base - (base - 0.08) * frac
            pu = base - f_true * (base - pw)
            noise = lambda: (rng.normal(0, 0.01, n)).tolist()
            rows.append(dict(t=t, p_w_dev=(pw + np.array(noise()[:64])).tolist(), p_u_dev=(pu + np.array(noise()[:64])).tolist(),
                             p_w_test=(pw + np.array(noise())).tolist(), p_u_test=(pu + np.array(noise())).tolist()))
        return dict(curve=rows)
    runs = {}; fc = {}
    truth = {0: 0.1, 2: 0.6, 4: 0.95}
    for k in (0, 2, 4):
        for s in (5, 6, 7):
            runs[f'cue_k{k}_s{s}'] = curve(truth[k], 200); fc[f'cue_k{k}_s{s}'] = 0.95
    r = score(runs, fc)
    print('fixture A (rho .95, true f .1/.6/.95): status', r['status_before_gates'], {k: (v['verdict'], round(v['F'], 3)) for k, v in r['sizes'].items()})
    fc2 = {n: truth[int(n[5])] for n in fc}
    r2 = score(runs, fc2)
    print('fixture B (rho = true f): status', r2['status_before_gates'], {k: (v['verdict'], round(v['F'], 3)) for k, v in r2['sizes'].items()})
    runs['cue_k4_s7'] = curve(0.95, None)
    r3 = score(runs, fc2)
    print('fixture C (k4_s7 never crosses): status', r3['status_before_gates'], r3['sizes']['k4']['verdict'], r3['cells']['cue_k4_s7']['censored'])

if __name__ == '__main__':
    if sys.argv[1] == '--fixture':
        fixture(); sys.exit()
    rd, fcf = sys.argv[1], sys.argv[2]
    runs = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(os.path.join(rd, '*.json'))}
    fc = json.load(open(fcf))
    res = score(runs, fc); res['controls'] = coin_nopen(runs); res['shuffle_null'] = shuffle_null(runs, fc)
    out = sys.argv[3] if len(sys.argv) > 3 else 'vera_score.json'
    json.dump(res, open(out, 'w'), indent=1, default=float)
    print('STATUS (before gates):', res['status_before_gates'], '| 9-cell agree:', res['n_agree_9'])
    for k, v in res['sizes'].items():
        print(k, v)
    for n, c in res['cells'].items():
        print(n, {kk: c.get(kk) for kk in ('t_c', 'censored', 'drop_W', 'drop_U', 'f', 'rho0', 'agree', 'T_switch')})
    print('race', res['race']); print('controls', res['controls']); print('shuffle null', res['shuffle_null'])
