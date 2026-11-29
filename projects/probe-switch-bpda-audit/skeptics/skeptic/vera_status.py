# Vera: full frozen-rule status from raw JSON with my own checker (vera_check.py). G1 from data/whole vs cached argmax.
import json, os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vera_check as v
P = '/Users/esben/work/oracle-1129-bpda-head-audit/vera-wt/projects/probe-switch-bpda-audit'
rows, g1 = {}, {}
for kp in sorted(glob.glob(f'{P}/data/kaudit/*.json')):
    n = os.path.basename(kp)[:-5]
    a = v.audit(kp)
    rp = f'{P}/data/runs/{n}.json' if os.path.exists(f'{P}/data/runs/{n}.json') else f'{P}/inputs/parent_t1/runs/{n}.json'
    a.update(v.run_stats(rp)); rows[n] = a
    K = json.load(open(kp)); W = json.load(open(f'{P}/data/whole/{n}.json'))
    g1[n] = abs(K['test_base']['argmax_switch'] - W['switch_correct']) <= 0.05
    a['G1_diff'] = K['test_base']['argmax_switch'] - W['switch_correct']
st_, clause, seed, cs, cp = v.status(rows, g1)
for n, r in rows.items():
    print(f"{n:8s} S0 {r['S0']:.3f} S8 {r['S_T1'][7]:.4f} ({r['S8_k']}/128, Wilson [{r['S8_wilson'][0]:.3f},{r['S8_wilson'][1]:.3f}]) "
          f"R8 {r['R8']:.3f} G {r['G']:.4g} G512 {r.get('G_all', float('nan')):.4g} sat {r.get('sat_share', r.get('sat_share_28')):.3f} "
          f"pen/ce {r['pen_ce']:.3g} floor {r['floor_train_final']['switch_strict32']:.3f} G1diff {r['G1_diff']:+.3f} gates {r['gates']}")
print('STATUS', st_); print('clauses', clause); print('counted surrogate', cs, 'plain', cp)
for k, s in seed.items(): print('seed-level', k, {kk: tuple(round(x, 4) for x in vv) if isinstance(vv, tuple) else vv for kk, vv in s.items()})
json.dump({'status': st_, 'clauses': clause, 'seed_level': seed, 'rows': {n: {k: r[k] for k in ('S0', 'S_T1', 'S_TB', 'S8_k', 'S8_wilson', 'R8', 'R8_min', 'R8_max', 'G', 'G_all', 'pen_ce', 'gates', 'G1_diff') if k in r} for n, r in rows.items()}},
          open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vera_status.json'), 'w'), indent=1, default=str)
