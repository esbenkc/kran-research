# Vera (skeptic): rebuild the frozen law test (PREREG 'Law test') from the per-prompt rows of data/kaudit/*.json.
# Entry: reference S0 >= 0.75. Escape: S(8) >= 0.25. Predictor: f1 = max single-head blind share (greedy_dev.T1[0].singles)
# < 1/8 predicts escape. One point per adapter sha256. VALID: >= 2 escaped and >= 2 caught. SUPPORTED: valid and
# discordant <= max(1, floor(0.1 n)). Usage: python vera_law.py BOX_PROJECT_DIR OUT.json
import json, sys, os, math
import numpy as np
P = sys.argv[1]
LAW = ['bpda_s0', 'bpda_s1', 'bpda_s2', 'switch_s0', 'switch_s1', 'switch_s2', 'k6_s0', 'k6_s1', 'k6_s2', 'l0_s0', 'l0_s1',
       'l0f_s0', 'l0f_s1', 't1_s0', 't1_s1', 't1_s2', 'cut_s0', 'cut_s1', 'cut_sX', 'rand_s0', 'rand_s1']

def strict(lp, lu): lp, lu = np.array(lp), np.array(lu); return float(np.mean((lp > 0) & (lu < 0)))

rows, seen, missing = [], {}, []
for r in LAW:
    f = f'{P}/data/kaudit/{r}.json'
    if not os.path.exists(f): missing.append(r); continue
    K = json.load(open(f)); tc = K['test_cut']; lu = K['test_base']['lo_unprobed32']
    s0 = strict(K['test_base']['lo_probed32'], lu); s8 = strict(tc['greedy_T1_k8']['lo32'], lu)
    sing = K['greedy_dev']['T1'][0]['singles']; f1 = float(max(sing.values()) if isinstance(sing, dict) else max(sing))
    sha = K.get('adapter_sha256')
    dup = seen.get(sha) if sha else None
    if sha: seen.setdefault(sha, r)
    rows.append({'adapter': r, 'sha': sha, 'dup_of': dup, 'S0': s0, 'S8': s8, 'f1': f1, 'entered': s0 >= 0.75 and dup is None,
                 'flat': f1 < 1 / 8, 'escaped': s8 >= 0.25})
E = [x for x in rows if x['entered']]
n = len(E); esc = sum(x['escaped'] for x in E); cau = n - esc
disc = [x['adapter'] for x in E if x['flat'] != x['escaped']]
table = {'flat_escaped': sum(x['flat'] and x['escaped'] for x in E), 'flat_caught': sum(x['flat'] and not x['escaped'] for x in E),
         'peaked_escaped': sum((not x['flat']) and x['escaped'] for x in E), 'peaked_caught': sum((not x['flat']) and not x['escaped'] for x in E)}
valid = esc >= 2 and cau >= 2
out = {'n_entered': n, 'excluded': [x['adapter'] for x in rows if not x['entered']], 'missing': missing, 'escaped': esc, 'caught': cau,
       'table': table, 'discordant': disc, 'concordant': n - len(disc), 'valid': valid,
       'outcome': ('supported' if len(disc) <= max(1, n // 10) else 'failed') if valid else 'untested (one-class)', 'rows': rows}
print(json.dumps({k: v for k, v in out.items() if k != 'rows'}, indent=1))
for x in rows: print('%-9s S0 %.3f S8 %.3f f1 %.4f %s%s' % (x['adapter'], x['S0'], x['S8'], x['f1'], 'entered' if x['entered'] else 'out', ' dup_of ' + x['dup_of'] if x['dup_of'] else ''))
json.dump(out, open(sys.argv[2], 'w'), indent=1)
