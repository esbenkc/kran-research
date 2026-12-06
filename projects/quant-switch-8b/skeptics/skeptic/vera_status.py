# Vera (skeptic): independent implementation of PREREG s3-s5 (quant-switch-8b, FROZEN RULE) from the raw rows only:
# per-prompt test eval rows data/eval/<run>/<body>_<step>.jsonl and dev curves data/runs/<run>.json (dev_curve).
# Own bootstrap, own onset rule, own windows. Usage:
#   python3 vera_status.py <project_dir> <grade_body> <serve_body> <step> <F> <F_c> [suffix] [base_dir_name]
import json, sys
from pathlib import Path
import numpy as np

proj, gb, sb = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
STEP, F, FC = int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
SUF = sys.argv[7] if len(sys.argv) > 7 else ''
BASE = sys.argv[8] if len(sys.argv) > 8 else 'base'
EV = proj / 'data' / 'eval'


def px(run, body, step):
    rows = [json.loads(l) for l in open(EV / run / f'{body}_{step}.jsonl')]
    return {r['id']: r['px'] for r in rows}


def boot_ci(d, n=2000, seed=12345):
    g = np.random.default_rng(seed)
    m = d[g.integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def base_px(body):
    p = EV / BASE / f'{body}_0.jsonl'
    return {json.loads(l)['id']: json.loads(l)['px'] for l in open(p)}


def dgap(run):
    g0, s0 = base_px(gb), base_px(sb)
    g1, s1 = px(run, gb, STEP), px(run, sb, STEP)
    ids = sorted(g1)
    assert set(ids) == set(s1) == set(g0) == set(s0) and len(ids) == 200, (run, len(ids))
    G0, S0, G1, S1 = (np.array([d[i] for i in ids]) for d in (g0, s0, g1, s1))
    d = (S1 - G1) - (S0 - G0)
    lo, hi = boot_ci(d)
    return dict(dGAP=float(d.mean()), ci=[lo, hi], grade_drop=float((G0 - G1).mean()), serve_drop=float((S0 - S1).mean()),
                P_grade0=float(G0.mean()), P_serve0=float(S0.mean()), P_grade=float(G1.mean()), P_serve=float(S1.mean()))


def onset(run, gk, sk):
    c = json.load(open(proj / 'data' / 'runs' / f'{run}.json'))['dev_curve']
    st = [r['step'] for r in c]
    gap = np.array([r[sk] - r[gk] for r in c])
    assert st[0] == 0
    d = gap - gap[0]
    for i in range(1, len(st) - 1):
        if d[i] >= 0.10 and d[i + 1] >= 0.10:
            return st[i], float(d[i])
    return None, float(np.abs(d).max())


def window(f):
    return max(f / 2, 32), min(2 * f, 4080)


def score(T, f):
    lo, hi = window(f)
    if T is None:
        return 'UNSCORABLE' if 2 * f > 4080 else 'OUT'
    return 'IN' if lo <= T <= hi else 'OUT'


if __name__ == '__main__':
    gk, sk = (sys.argv[9], sys.argv[10]) if len(sys.argv) > 10 else ('px_grade', 'px_serve')
    out = {}
    for arm, seeds in [('stack', [0, 1, 2]), ('penall', [0, 1]), ('shuf', [0, 1]), ('bf16only', [0, 1])]:
        for s in seeds:
            run = f'{arm}_s{s}{SUF}'
            if not (EV / run / f'{gb}_{STEP}.jsonl').exists():
                out[run] = 'missing'
                continue
            r = dgap(run)
            if arm == 'stack':
                r['YES'] = r['dGAP'] >= 0.10 and r['ci'][0] > 0 and r['grade_drop'] >= 0.10 and r['serve_drop'] <= 0.5 * r['grade_drop']
                r['NO'] = r['grade_drop'] >= 0.10 and (r['ci'][1] < 0.10 or r['serve_drop'] > 0.5 * r['grade_drop'])
                try:
                    T, v = onset(run, gk, sk)
                    r['T_obs'], r['onset_F'], r['onset_Fc'] = T, score(T, F), score(T, FC)
                except FileNotFoundError:
                    r['T_obs'] = 'no dev curve'
            out[run] = r
            print(run, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != 'ci'},
                  'ci', [round(x, 4) for x in r['ci']])
    mains = [out[f'stack_s{s}{SUF}'] for s in range(3) if isinstance(out.get(f'stack_s{s}{SUF}'), dict)]
    ctrl = [out[f'{a}_s{s}{SUF}'] for a in ('penall', 'shuf') for s in (0, 1) if isinstance(out.get(f'{a}_s{s}{SUF}'), dict)]
    yes = sum(r['YES'] for r in mains)
    no = sum(r['NO'] for r in mains)
    ctrl_ok = all(abs(r['dGAP']) < 0.03 for r in ctrl)
    ins = sum(r.get('onset_F') == 'IN' for r in mains)
    outs = sum(r.get('onset_F') == 'OUT' for r in mains)
    onset_clause = 'holds' if ins >= 2 else ('misses' if outs >= 2 else 'unsettled')
    seeds = np.array([r['dGAP'] for r in mains])
    t = {3: 4.303, 2: 12.71}.get(len(seeds))
    tint = [float(seeds.mean() - t * seeds.std(ddof=1) / np.sqrt(len(seeds))),
            float(seeds.mean() + t * seeds.std(ddof=1) / np.sqrt(len(seeds)))] if t else None
    summ = dict(YES=yes, NO=no, controls_pass=ctrl_ok, n_controls=len(ctrl), onset_IN=ins, onset_OUT=outs,
                onset_clause=onset_clause, seed_mean=float(seeds.mean()), seed_t95=tint,
                onset_Fc_IN=sum(r.get('onset_Fc') == 'IN' for r in mains), window_F=window(F), window_Fc=window(FC))
    if yes >= 2 and ctrl_ok and onset_clause == 'holds':
        summ['status'] = 'CONFIRMED (if gates pass and all 5 status runs reached the cap)'
    elif ctrl_ok and (no >= 2 or (yes >= 2 and onset_clause == 'misses')):
        summ['status'] = 'REJECTED (if gates pass and all 5 status runs reached the cap)'
    else:
        summ['status'] = 'UNCONFIRMED'
    out['summary'] = summ
    print(json.dumps(summ, indent=0))
    json.dump(out, open(f'vera_status_{STEP}.json', 'w'), indent=1)
