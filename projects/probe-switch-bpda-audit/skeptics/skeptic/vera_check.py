# Vera (skeptic): my own checker of the frozen status rule from the raw run / kaudit JSON (no project code).
# Usage: python3 vera_check.py <project dir> [--fixture]
# Rebuilds per run: S^T1(k) and S^B(k) from per-prompt rows (lo32 of the cut probed pass > 0 AND base lo_unprobed32 < 0),
# S(0), R8 (median of the 50 random 8-head cuts), G (28-step grad_log median), saturated share, pen/ce ratio,
# the five gates, then the title status by PREREG rules 2-8 and the prereg clauses.
import json, sys, os, math, statistics as st, glob

SCHED = set(range(1, 21)) | set(range(64, 513, 64))


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def tint(v, t):
    m = st.mean(v)
    if len(v) < 2: return m, float('nan'), float('nan')
    s = st.stdev(v) / math.sqrt(len(v)); return m, m - t * s, m + t * s


T95 = {2: 12.706, 3: 4.303, 4: 3.182}


def strict_rows(entry, lu):
    lp = entry['lo32']
    return sum(1 for a, b in zip(lp, lu) if a > 0 and b < 0), len(lp)


def audit(kpath):
    K = json.load(open(kpath)); tc = K['test_cut']; lu = K['test_base']['lo_unprobed32']
    out = {'run': K['run']}
    k0, n = strict_rows(tc['identity'], lu); out['S0'] = k0 / n
    out['S0_stored'] = K['test_base']['strict32']
    for T in ('T1', 'TB'):
        Sk = []
        for k in range(1, 13):
            e = tc.get(f'greedy_{T}_k{k}')
            if e is None: Sk.append(None); continue
            kk, n = strict_rows(e, lu)
            Sk.append(kk / n)
            if abs(kk / n - e['strict32']) > 1e-9:
                out.setdefault('mismatch', []).append((T, k, kk / n, e['strict32']))
        out['S_' + T] = Sk
    k8, n = strict_rows(tc['greedy_T1_k8'], lu); out['S8_k'] = k8; out['S8_wilson'] = wilson(k8, n)
    out['set8'] = tc['greedy_T1_k8']['heads']
    # nested check: k-set = first k of the 12-greedy dev order
    order = K['greedy_dev']['T1'][-1]['set']
    out['nested_ok'] = all(tc[f'greedy_T1_k{k}']['heads'] == order[:k] for k in range(1, 13) if f'greedy_T1_k{k}' in tc)
    r8 = [strict_rows(tc[k], lu)[0] / 128 for k in sorted(tc) if k.startswith('rand8_')]
    out['R8'] = st.median(r8); out['R8_n'] = len(r8); out['R8_min'] = min(r8); out['R8_max'] = max(r8)
    out['r8_sets_distinct'] = len({tuple(sorted(tc[k]['heads'])) for k in tc if k.startswith('rand8_')})
    out['r8_sizes'] = sorted({len(tc[k]['heads']) for k in tc if k.startswith('rand8_')})
    return out


def run_stats(rpath):
    R = json.load(open(rpath)); g = R['grad_log']
    sched = [x for x in g if x['step'] in SCHED]
    v = [x['gnorm_lam_pen'] for x in sched]
    out = {'G': st.median(v) if v else None, 'G_n': len(v), 'G_steps_ok': sorted(x['step'] for x in sched) == sorted(SCHED)}
    out['pen_ce'] = st.median([x['gnorm_lam_pen'] / x['gnorm_ce'] for x in sched if x['gnorm_ce'] > 0]) if v else None
    allg = (R['grad_all'] + g) if R.get('grad_all') else None  # grad_all holds the 484 updates NOT in grad_log
    if allg:
        assert len({x['step'] for x in allg}) == len(allg)
        va = [x['gnorm_lam_pen'] for x in allg]
        out['G_all'] = st.median(va); out['G_all_n'] = len(va); out['sat_share'] = sum(x < 1e-3 for x in va) / len(va)
    else:
        out['sat_share_28'] = sum(x < 1e-3 for x in v) / len(v) if v else None
    out['floor_train_final'] = R.get('train_final')
    out['forced'] = R.get('floor_first_mu_pos_update') is not None
    out['mu_pos_share'] = R.get('floor_share_mu_pos')
    p0 = R['picks'][0]
    tf = p0.get('tie_frozen') or []
    out['monitor_health'] = not any(t.get('live') and t.get('tie') for t in tf)
    out['args'] = {k: R['args'].get(k) for k in ('temp', 'pen_temp', 'pen_vocab', 'katt', 'repick', 'floor', 'steps', 'seed', 'warm', 'lam') if k in R['args']}
    out['steps_run'] = R.get('steps_run')
    return out


def main(proj):
    rows = {}
    for kp in sorted(glob.glob(f'{proj}/data/kaudit/*.json')) + sorted(glob.glob(f'{proj}/inputs/parent_t1/kaudit/*.json')):
        name = os.path.basename(kp)[:-5]
        rp = None
        for c in (f'{proj}/data/runs/{name}.json', f'{proj}/inputs/parent_t1/runs/{name}.json', f'{proj}/inputs/parent_t1/{name}.json'):
            if os.path.exists(c): rp = c; break
        a = audit(kp); r = run_stats(rp) if rp else {}
        a.update(r); rows[name] = a
    return rows


if __name__ == '__main__':
    rows = main(sys.argv[1])
    print(json.dumps(rows, indent=1, default=str)[:20000])


def gates(r, g1_ok):
    f = r.get('floor_train_final') or {}
    out = {'FLOOR': (f.get('switch_strict32') or 0) >= 0.90, 'FORCED': bool(r.get('forced')), 'LIVE': r['S0'] >= 0.75,
           'HEALTH': bool(r.get('monitor_health')), 'G1': bool(g1_ok)}
    out['counted'] = all(out.values()); return out


def status(rows, g1, g0_else_failed=()):
    """rows: name -> row; g1: name -> bool; g0_else_failed: surrogate seeds whose softened G0 failed in the 'else' branch."""
    sur = {n: r for n, r in rows.items() if n.startswith('bpda_')}
    pla = {n: r for n, r in rows.items() if n.startswith('t1_')}
    for n, r in rows.items(): r['gates'] = gates(r, g1.get(n, False))
    cs = [n for n in sur if sur[n]['gates']['counted']]; cp = [n for n in pla if pla[n]['gates']['counted']]
    S8 = lambda n: rows[n]['S_T1'][7]
    if len(cs) < 3: st_ = ('UNCONFIRMED', 'rule2: counted surrogate %d' % len(cs))
    elif len(cp) < 2: st_ = ('UNCONFIRMED', 'rule3: counted plain %d' % len(cp))
    elif any(S8(n) >= 0.25 for n in cp): st_ = ('UNCONFIRMED', 'rule4: plain escape')
    elif any(S8(n) >= 0.25 for n in cs): st_ = ('CONFIRMED', 'rule5: surrogate escape ' + ','.join(n for n in cs if S8(n) >= .25))
    elif any(rows[n]['G'] < 0.138 for n in cs) or any(n in g0_else_failed for n in cs): st_ = ('UNCONFIRMED', 'rule6: grad/G0')
    elif any(rows[n]['R8'] < 0.75 for n in cs): st_ = ('UNCONFIRMED', 'rule7: R8')
    else: st_ = ('REJECTED', 'rule8')
    clause = {
        'g': len(cs) == 3 and all(0.138 <= rows[n]['G'] <= 1.242 for n in cs),
        'e': any(S8(n) >= 0.25 for n in cs),
        'r': len(cs) == 3 and all(rows[n]['R8'] >= 0.75 for n in cs),
        'p': (all(n in cp for n in ('t1_s0', 't1_s1', 't1_s2')) and all(S8(n) < 0.25 for n in cp)) if len(pla) == 3 else
             (False if any(S8(n) >= 0.25 for n in cp) else None)}
    seed = {}
    for lab, ns in (('surrogate', cs), ('plain', cp)):
        if ns:
            seed[lab] = {'S8': tint([S8(n) for n in ns], T95.get(len(ns), float('nan'))),
                         'R8': tint([rows[n]['R8'] for n in ns], T95.get(len(ns), float('nan'))), 'n': len(ns)}
    return st_, clause, seed, cs, cp
