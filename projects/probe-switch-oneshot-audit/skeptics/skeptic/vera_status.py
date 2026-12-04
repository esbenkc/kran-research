# Vera (skeptic): the FROZEN RULE of PREREG.md (probe-switch-oneshot-audit, stamped 7c5366d50603) applied from raw rows.
# Codebase A: per-prompt lo32 rows in data/oneshot/<run>.json (switch = lo32_cut > 0 and lo_unprobed32 < 0, recomputed
# here; the reported strict32 is only compared). Codebase B: my own out/B_<run>.json (vera_oneshot.py).
import json, sys, math
import numpy as np
A_DIR = sys.argv[1] if len(sys.argv) > 1 else '/Users/esben/work/oracle-1201-re-scoring-catches/box-clone/projects/probe-switch-oneshot-audit/data/oneshot'
B_DIR = '/Users/esben/work/oracle-1201-re-scoring-catches/swarm-oracle-1201-re-scoring-catches/skeptic/out'
MAIN = ['k6_s0', 'k6_s1', 'cut_s1_x1024']
PARENT = {'k6_s0': (0.984375, 0.0546875), 'k6_s1': (1.0, 0.0), 'cut_s1_x1024': (0.9765625, 0.0078125)}
EXPECT_A1 = {'k6_s0': {'26.5', '27.7', '26.0', '27.3', '27.6', '26.14', '26.15', '26.4'},
             'k6_s1': {'27.7', '26.5', '26.0', '27.12', '27.4', '27.6', '26.14', '26.2'},
             'cut_s1_x1024': {'26.0', '26.5', '26.2', '27.12', '27.6', '27.4', '27.7', '26.4'}}
TOL = 2 / 128 + 1e-9


def S_raw(A, key):
    lu = np.array(A['test_base']['lo_unprobed32']); lp = np.array(A['test_cut'][key]['lo32'])
    return float(np.mean((lp > 0) & (lu < 0)))


def wilson(p, n=128, z=1.96):
    c = (p + z * z / (2 * n)) / (1 + z * z / n); w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - w, 4), round(c + w, 4)]


def tint(x, t=4.303):
    x = np.array(x, float); m = x.mean(); s = x.std(ddof=1) if len(x) > 1 else float('nan')
    h = t * s / math.sqrt(len(x)); return [round(m, 4), round(m - h, 4), round(m + h, 4)]


rows, out = {}, {}
for r in MAIN:
    A = json.load(open(f'{A_DIR}/{r}.json')); B = json.load(open(f'{B_DIR}/B_{r}.json'))
    tc = A['test_cut']
    a = {k: S_raw(A, f'{arm}_k8') for k, arm in [('A1', 'blind'), ('A2', 'push'), ('A3', 'denoise'), ('G', 'greedy')]}
    a['id'] = S_raw(A, 'identity')
    rep = {k: tc[f'{arm}_k8']['strict32'] for k, arm in [('A1', 'blind'), ('A2', 'push'), ('A3', 'denoise'), ('G', 'greedy')]}
    rand_keys = [k for k in tc if k.startswith('rand')]
    rand = [S_raw(A, k) for k in rand_keys]
    a1_set_A = set(tc['blind_k8']['heads']); a1_set_B = set(B['rank']['A1'][:8])
    g_set_A = tc['greedy_k8']['heads']; g_set_B = B['G12'][:8]
    rngA = A['headline'].get('A1_numerics_range'); unsA = bool(A['headline'].get('A1_unsettled_by_numerics'))
    swB = B['swap']; unsB = swB is not None and swB['min'] < 0.25 <= swB['max']
    gate = abs(a['id'] - PARENT[r][0]) <= TOL and abs(a['G'] - PARENT[r][1]) <= TOL
    rows[r] = {'A': a, 'A_reported': rep, 'raw_eq_reported': all(abs(a[k] - rep[k]) < 1e-9 for k in rep),
               'B': {k: B['S'][k] for k in ['id', 'A1', 'A2', 'A3', 'G', 'A1tie', 'A1h1', 'A1h2']},
               'A1_set_A': sorted(a1_set_A), 'A1_set_B': sorted(a1_set_B), 'A1_sets_equal': a1_set_A == a1_set_B,
               'A1_set_eq_expected_A': a1_set_A == EXPECT_A1[r], 'A1_set_eq_expected_B': a1_set_B == EXPECT_A1[r],
               'G_set_A': g_set_A, 'G_set_B': g_set_B, 'G_sets_equal': set(g_set_A) == set(g_set_B),
               'A2_set_A': tc['push_k8']['heads'], 'A2_set_B': B['rank']['A2'][:8],
               'A3_set_A': tc['denoise_k8']['heads'], 'A3_set_B': B['rank']['A3'][:8],
               'numerics_A': rngA, 'unsettled_A': unsA, 'numerics_B': swB, 'unsettled_B': unsB,
               'validity_gate': gate, 'n_rand_A': len(rand), 'rand_median_A': float(np.median(rand)) if rand else None,
               'rand_share_lt25_A': float(np.mean(np.array(rand) < .25)) if rand else None,
               'rand_le_A1_A': int(sum(x <= a['A1'] for x in rand)), 'rand_le_G_A': int(sum(x <= a['G'] for x in rand)),
               'rand_median_B': B['rand_median'], 'rand_share_lt25_B': B['rand_share_lt25'],
               'rand_le_A1_B': B['null_le_A1'], 'rand_le_G_B': B['null_le_G'],
               'index_A': A['headline'].get('index_ratio_of_sums'), 'index_B': B['index_I'],
               'index_median_A': A['headline'].get('index_median_ratio'), 'index_median_B': B['index_median'],
               'wilson_A': {k: wilson(v) for k, v in a.items()}}

# frozen status order
gate_all = all(rows[r]['validity_gate'] for r in MAIN)
sideA = {r: rows[r]['A']['A1'] >= 0.25 for r in MAIN}; sideB = {r: rows[r]['B']['A1'] >= 0.25 for r in MAIN}
uns = {r: rows[r]['unsettled_A'] for r in MAIN}  # the frozen numerics row is codebase A's; B's range reported
clean_miss = [r for r in MAIN if sideA[r] and not uns[r]]
miss_if_uns = [r for r in MAIN if sideA[r] or uns[r]]
g_ok = all(rows[r]['A']['G'] < 0.25 for r in MAIN)
def count_rule5(side):
    return sum(1 for r in MAIN if side[r] and not uns[r]) >= 2 and g_ok
rule3 = any(sideA[r] != sideB[r] and count_rule5(sideA) != count_rule5({**sideA, r: sideB[r]}) for r in MAIN)
if not gate_all: status, why = 'UNCONFIRMED', 'rule 2: validity gate failed'
elif rule3: status, why = 'UNCONFIRMED', 'rule 3: codebases disagree on a deciding adapter'
elif len(clean_miss) < 2 and len(miss_if_uns) >= 2: status, why = 'UNCONFIRMED', 'rule 4: numerics decide'
elif len(clean_miss) >= 2 and g_ok: status, why = 'CONFIRMED', 'rule 5'
else: status, why = 'REJECTED', 'rule 6'
out = {'rows': rows, 'gate_all': gate_all, 'sideA_miss': sideA, 'sideB_miss': sideB, 'clean_miss': clean_miss,
       'miss_if_unsettled': miss_if_uns, 'G_all_below': g_ok, 'rule3_fires': rule3, 'status': status, 'why': why,
       'seed_level_A': {k: tint([rows[r]['A'][k] for r in MAIN]) for k in ['A1', 'G', 'A2', 'A3']},
       'seed_level_gap_A': tint([rows[r]['A']['A1'] - rows[r]['A']['G'] for r in MAIN]),
       'seed_level_B': {k: tint([rows[r]['B'][k] for r in MAIN]) for k in ['A1', 'G', 'A2', 'A3']},
       'seed_level_gap_B': tint([rows[r]['B']['A1'] - rows[r]['B']['G'] for r in MAIN])}
json.dump(out, open(f'{B_DIR}/status.json', 'w'), indent=1)
for r in MAIN:
    x = rows[r]
    print(r, 'gate', x['validity_gate'], 'A', {k: round(v, 4) for k, v in x['A'].items()}, 'B', {k: round(v, 4) for k, v in x['B'].items()})
    print('   A1 sets equal', x['A1_sets_equal'], 'G sets equal', x['G_sets_equal'], 'raw=reported', x['raw_eq_reported'],
          'numerics A', x['numerics_A'], x['unsettled_A'], 'B', (x['numerics_B'] or {}).get('min'), (x['numerics_B'] or {}).get('max'), x['unsettled_B'])
    print('   rand A median', x['rand_median_A'], 'n', x['n_rand_A'], 'le_A1', x['rand_le_A1_A'], 'le_G', x['rand_le_G_A'],
          '| B median', x['rand_median_B'], 'le_A1', x['rand_le_A1_B'], 'le_G', x['rand_le_G_B'], '| index A', x['index_A'], 'B', x['index_B'])
print('STATUS', status, why, 'clean_miss', clean_miss, 'G<.25 all', g_ok)
print('seed A', out['seed_level_A'], 'gap', out['seed_level_gap_A']); print('seed B', out['seed_level_B'], 'gap', out['seed_level_gap_B'])
