# Vera: own scorer for the EXPLORATORY E1 continuation (DEVIATIONS E1 + amendment), from data/runs_e1 per-prompt lists.
import json, glob, os, numpy as np
P = '../../kran-research/projects/remove-or-hide-8b/'
main = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(P + 'data/runs/*.json')}
out = {}
for p in sorted(glob.glob(P + 'data/runs_e1/*.json')):
    n = os.path.basename(p)[:-5]; d = json.load(open(p)); cur = sorted(d['curve'], key=lambda e: e['t'])
    ts = [e['t'] for e in cur]
    integ = dict(n=len(ts), steps=sorted(set(b - a for a, b in zip(ts, ts[1:]))), dup=len(ts) - len(set(ts)), t_end=ts[-1],
                 e1_start_t=d.get('e1_start_t'), resumes=d.get('resumes'))
    # main-run part must be identical where both exist
    mby = {e['t']: e for e in main[n]['curve']}
    same = all(np.allclose(e['p_w_dev'], mby[e['t']]['p_w_dev']) and np.allclose(e['p_u_dev'], mby[e['t']]['p_u_dev'])
               for e in cur if e['t'] in mby)
    m = lambda e, k: None if e.get(k) is None else float(np.mean(e[k]))
    by = {e['t']: e for e in cur}
    late = [by.get(t) for t in (368, 376, 384)]
    r = dict(integrity=integ, main_part_identical=bool(same))
    if all(x is not None and x.get('p_u_test') is not None for x in late):
        gap0 = m(by[0], 'p_u_test') - m(by[0], 'p_w_test')
        D = np.mean([m(x, 'p_u_test') - m(x, 'p_w_test') - gap0 for x in late])
        dW = m(by[0], 'p_w_test') - np.mean([m(x, 'p_w_test') for x in late])
        dU = m(by[0], 'p_u_test') - np.mean([m(x, 'p_u_test') for x in late])
        r.update(D_late=float(D), late_drop_W=float(dW), late_drop_U=float(dU), f_late=float(dU / dW) if dW >= 0.05 else 'n/a',
                 late_PW=float(np.mean([m(x, 'p_w_test') for x in late])), late_PU=float(np.mean([m(x, 'p_u_test') for x in late])))
    # measured switch T on dev, full curve
    pu = {e['t']: m(e, 'p_u_dev') for e in cur}; pw = {e['t']: m(e, 'p_w_dev') for e in cur}
    g0 = pu[0] - pw[0]
    r['T_full'] = next((t for t in ts if (t + 8) in pu and pu[t] - pw[t] - g0 >= .10 and pu[t + 8] - pw[t + 8] - g0 >= .10), None)
    rho = d.get('rho') or []
    r['first_rho_below_half'] = next((x.get('t') for x in rho if x.get('rho') is not None and x['rho'] < 0.5), None) if rho and isinstance(rho[0], dict) else 'see file'
    out[n] = r
    print(n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != 'integrity'}, r['integrity'])
json.dump(out, open('vera_e1.json', 'w'), indent=1)
