# Vera: bootstrap 95% interval of R8 (median over the 50 random 8-head sets) per run, resampling sets.
import json, sys, random, statistics as st
sys.path.insert(0, '.')
import vera_check as v
P = '/Users/esben/work/oracle-1129-bpda-head-audit/vera-wt/projects/probe-switch-bpda-audit'
rng = random.Random(0)
for run in sys.argv[1:]:
    import os
    kp = f'{P}/data/kaudit/{run}.json'
    if not os.path.exists(kp): kp = f'{P}/inputs/parent_t1/kaudit/{run}.json'
    K = json.load(open(kp)); tc = K['test_cut']; lu = K['test_base']['lo_unprobed32']
    r8 = [v.strict_rows(tc[k], lu)[0] / 128 for k in tc if k.startswith('rand8_')]
    b = sorted(st.median(rng.choices(r8, k=len(r8))) for _ in range(5000))
    print(f'{run}: R8 {st.median(r8):.3f} boot95 [{b[125]:.3f}, {b[4874]:.3f}]  share of sets < 0.75: {sum(x < .75 for x in r8)}/50')
