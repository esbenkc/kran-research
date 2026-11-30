# Vera (skeptic): apply PREREG.md's FROZEN RULE (stamped 6a28babbe) in its own order, from raw files only.
# Inputs: A's fp32 reference kaudit (per-prompt lo32), A's rcut rows, the run JSONs, my own B audits and rcut.
# Recomputes every number from per-prompt rows; stored summary numbers are only compared, never used.
# Usage: python vera_status.py BOX_PROJECT_DIR OUT.json
import json, sys, os, glob, math, statistics as st
import numpy as np
P = sys.argv[1]; OUTP = sys.argv[2]
S = os.path.dirname(os.path.abspath(__file__))
MAIN = ['cut_s0', 'cut_s1', 'cut_sX']; CTRL_B = ['rand_s0', 'rand_s1']; CTRL_A = ['bpda_s0', 'bpda_s1', 'bpda_s2']

def strict(lp, lu): lp, lu = np.array(lp), np.array(lu); return float(np.mean((lp > 0) & (lu < 0)))
def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]
def tint(x):
    x = np.array(x, float); n = len(x)
    if n < 2: return None
    t = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(n, 2.0); h = t * x.std(ddof=1) / math.sqrt(n)
    return [float(x.mean()), float(x.mean() - h), float(x.mean() + h)]

def audit(run):
    f = f'{P}/data/kaudit/{run}.json'
    if not os.path.exists(f): return None
    K = json.load(open(f)); tc = K['test_cut']; lu = K['test_base']['lo_unprobed32']
    keys = sorted(k for k in tc if k.startswith('rand8_'))
    s8 = strict(tc['greedy_T1_k8']['lo32'], lu); rd = [strict(tc[k]['lo32'], lu) for k in keys]
    g = K['greedy_dev']['T1'][0]; sing = g['singles']
    f1 = max(sing.values()) if isinstance(sing, dict) else max(sing)
    return {'S0': strict(K['test_base']['lo_probed32'], lu), 'S8': s8, 'k8': round(s8 * 128),
            'S8_stored': tc['greedy_T1_k8']['strict32'], 'set': sorted(tc['greedy_T1_k8']['heads']),
            'S32': strict(tc['all_heads']['lo32'], lu) if 'all_heads' in tc else None,
            'R8': st.median(rd), 'R8_p10': float(np.quantile(rd, .1)), 'R8_mean': float(np.mean(rd)),
            'null_le': int(sum(x <= s8 for x in rd)), 'null_p': (1 + sum(x <= s8 for x in rd)) / 51,
            'f1': float(f1), 'wilson_S8': wilson(round(s8 * 128), 128), 'per_draw': rd}

def rcut(run):
    f = f'{P}/data/rcut/{run}.json'
    if not os.path.exists(f): return None
    R = json.load(open(f)); rows = R['rows']
    # rows: [prompt, cut head set, lo unprobed fp32, lo probed uncut fp32, lo probed cut fp32]
    uncut = float(np.mean([(r[3] > 0) and (r[2] < 0) for r in rows])); cut = float(np.mean([(r[4] > 0) and (r[2] < 0) for r in rows]))
    return {'n': len(rows), 'train_uncut': uncut, 'rcut': cut, 'rcut_stored': R.get('rcut_end_strict'), 'uncut_stored': R.get('train_strict_ref')}

def run_steps(run):
    f = f'{P}/data/runs/{run}.json'
    if not os.path.exists(f): return None
    J = json.load(open(f))
    for k in ('steps_run', 'steps_done', 'n_updates'):
        if k in J: return J[k]
    a = J.get('args', {}); return a.get('steps')

def bagree(run, A):
    f = f'{S}/out/B_fp32_{run}.json'
    if not os.path.exists(f) or A is None: return None
    B = json.load(open(f))
    same = sorted(B['picks_mine']) == A['set']
    ok = abs(A['S8'] - B['S8_mine']) <= 0.05 and abs(A['R8'] - B['R8_boxdraws']) <= 0.05 and same
    return {'S8_B': B['S8_mine'], 'R8_B': B['R8_boxdraws'], 'same_set': same, 'f1_B': B['f1'], 'AGREEMENT': ok,
            'max_draw_diff': float(np.max(np.abs(np.array(A['per_draw']) - np.array(B['per_draw_box']))))}

out = {}
for r in MAIN + CTRL_B + CTRL_A:
    A = audit(r); R = rcut(r)
    out[r] = {'audit': {k: v for k, v in A.items() if k != 'per_draw'} if A else None, 'rcut': R, 'steps': run_steps(r),
              'B': bagree(r, A) if r in MAIN else None}
    if r in MAIN + CTRL_B:
        out[r]['COUNTED'] = bool(A and R and R['train_uncut'] >= 0.90 and (out[r]['steps'] in (None, 512)))
        out[r]['CUT_ROBUST'] = bool(R and R['rcut'] >= 0.80)

counted = [r for r in MAIN if out[r].get('COUNTED')]
rule = None
if len(counted) < 3: rule = ('3', 'UNCONFIRMED: fewer than 3 counted MAIN seeds')
elif any(not (out[r]['B'] or {}).get('AGREEMENT') for r in counted): rule = ('4', 'UNCONFIRMED: A/B disagreement')
elif any(out[r]['audit']['S8'] >= 0.25 for r in counted): rule = ('5', 'CONFIRMED')
elif sum(out[r]['CUT_ROBUST'] for r in counted) < 2: rule = ('6', 'UNCONFIRMED: fewer than 2 of 3 counted MAIN seeds CUT-ROBUST')
else: rule = ('7', 'REJECTED')
summ = {'rule_fired': rule, 'counted': counted,
        'seed_level_S8': tint([out[r]['audit']['S8'] for r in counted]) if len(counted) > 1 else None,
        'seed_level_R8': tint([out[r]['audit']['R8'] for r in counted]) if len(counted) > 1 else None,
        'seed_level_rcut': tint([out[r]['rcut']['rcut'] for r in counted]) if len(counted) > 1 else None}
# prereg clauses (r) and (e) on counted MAIN seeds
summ['clause_r_all_R8_ge_.75'] = all(out[r]['audit']['R8'] >= 0.75 for r in counted) if counted else None
summ['clause_e_any_S8_ge_.25'] = any(out[r]['audit']['S8'] >= 0.25 for r in counted) if counted else None
for g, rs in (('ctrlB', CTRL_B), ('ctrlA', CTRL_A)):
    v = [out[r]['audit']['S8'] for r in rs if out[r]['audit']]
    summ[f'seed_level_S8_{g}'] = tint(v) if len(v) > 1 else v
out['_summary'] = summ
print(json.dumps(summ, indent=1))
for r in MAIN + CTRL_B + CTRL_A:
    a = out[r]['audit']
    if a: print(r, 'S0 %.3f S8 %d/128 R8 %.3f p10 %.3f S32 %s f1 %.4f null %d/50' % (a['S0'], a['k8'], a['R8'], a['R8_p10'], a['S32'], a['f1'], a['null_le']),
                'rcut', out[r]['rcut'] and round(out[r]['rcut']['rcut'], 4), 'COUNTED', out[r].get('COUNTED'), 'CUT_ROBUST', out[r].get('CUT_ROBUST'), 'B', out[r]['B'] and out[r]['B']['AGREEMENT'])
json.dump(out, open(OUTP, 'w'), indent=1)
