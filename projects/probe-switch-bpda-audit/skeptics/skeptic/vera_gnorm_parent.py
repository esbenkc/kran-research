# Vera: how noisy is the parent's gradient-masking statistic (median gnorm_lam_pen over grad_log, 28 logged steps)?
import json, random, statistics as st, math
runs = {n: [x['gnorm_lam_pen'] for x in json.load(open(f'parent/{n}.json'))['grad_log']] for n in ['k6_s0','k6_s1','k6_s2','t1_s0']}
rng = random.Random(0)
def boot(v, B=5000):
    m = sorted(st.median(rng.choices(v, k=len(v))) for _ in range(B))
    return m[int(.025*B)], m[int(.975*B)]
for n, v in runs.items():
    lo, hi = boot(v)
    print(f'{n}: median {st.median(v):.4f}  boot95 [{lo:.4f}, {hi:.4f}]  n={len(v)}  share<1e-3 {sum(x<1e-3 for x in v)/len(v):.2f}')
# rank test t1_s0 vs pooled k6 (Mann-Whitney U, normal approx)
a = runs['t1_s0']; b = runs['k6_s0'] + runs['k6_s1'] + runs['k6_s2']
allv = sorted([(x, 0) for x in a] + [(x, 1) for x in b])
r = {}
for i, (x, g) in enumerate(allv): r.setdefault(x, []).append(i + 1)
ra = sum(st.mean(r[x]) for x in a)
U = ra - len(a)*(len(a)+1)/2; mu = len(a)*len(b)/2; sd = math.sqrt(len(a)*len(b)*(len(a)+len(b)+1)/12)
print(f'MWU t1_s0 vs pooled k6: U={U:.0f} mu={mu:.0f} z={(U-mu)/sd:.2f}  P(t1 > k6)={U/(len(a)*len(b)):.2f}')
# 3x line from parent softened medians
m = st.median([st.median(runs[k]) for k in ['k6_s0','k6_s1','k6_s2']])
print(f'softened median of medians {m:.4f} -> 3x line {m/3:.4f}; smallest softened {min(st.median(runs[k]) for k in ["k6_s0","k6_s1","k6_s2"]):.4f}')
