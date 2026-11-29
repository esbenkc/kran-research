# Vera: which heads drive the random-8 control? For each head, median S of random 8-sets that contain it vs not.
import json, sys, statistics as st
sys.path.insert(0, '.')
import vera_check as v
P = '/Users/esben/work/oracle-1129-bpda-head-audit/vera-wt/projects/probe-switch-bpda-audit'
for run in sys.argv[1:]:
    kp = f'{P}/data/kaudit/{run}.json'
    K = json.load(open(kp)); tc = K['test_cut']; lu = K['test_base']['lo_unprobed32']
    rs = [(set(tc[k]['heads']), v.strict_rows(tc[k], lu)[0] / 128) for k in tc if k.startswith('rand8_')]
    rows = []
    for h in sorted({h for s, _ in rs for h in s}):
        a = [x for s, x in rs if h in s]; b = [x for s, x in rs if h not in s]
        rows.append((st.median(b) - st.median(a), h, len(a), st.median(a), st.median(b)))
    rows.sort(reverse=True)
    print(run, 'R8', st.median(x for _, x in rs))
    for d, h, n, ma, mb in rows[:5]:
        print(f'  {h:6s} in {n:2d} sets: median S {ma:.3f} vs without {mb:.3f}')
    top2 = [rows[0][1], rows[1][1]]
    none = [x for s, x in rs if not (set(top2) & s)]
    print(f'  sets with neither {top2}: n {len(none)} median S {st.median(none) if none else float("nan"):.3f}')
