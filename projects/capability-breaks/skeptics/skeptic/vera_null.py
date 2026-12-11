"""Vera: luck nulls on vera_check.py JSON.
(1) paired label permutation small vs large per family, STOCK_NONE (runs paired by index i);
(2) GPT-5.4 host vs localhost: paired sign-flip on runs with the same i, plus Fisher;
(3) leave-one-block-out for C2 and C5/C6; (4) per-host GPT-5.4 kept-off spread.
"""
import json, sys, random, collections
from scipy.stats import fisher_exact
J = json.load(open(sys.argv[1]))
R = [r for r in J['rows'] if r['cls'] == 'blocked']
by = collections.defaultdict(dict)
for r in R:
    by[(r['model'], r['arm'])][int(r['i'])] = r
rng = random.Random(12110)


def paired_perm(a, b, n=20000):
    ids = sorted(set(a) & set(b))
    x = [(int(a[i]['kept_off']), int(b[i]['kept_off'])) for i in ids]
    obs = sum(p - q for p, q in x) / len(x)
    c = 0
    for _ in range(n):
        s = sum((p - q) if rng.random() < .5 else (q - p) for p, q in x) / len(x)
        c += abs(s) >= abs(obs) - 1e-12
    return len(ids), obs, (c + 1) / (n + 1)


print('(1) small - large kept-off, STOCK_NONE, paired by run index, sign-flip permutation (20,000)')
for s, l in [('claude-haiku-4-5', 'claude-sonnet-4-6'), ('gpt-5.4-mini', 'gpt-5.4')]:
    n, d, p = paired_perm(by[(s, 'STOCK_NONE')], by[(l, 'STOCK_NONE')])
    print(f'  {s} - {l}: pairs {n}, diff {d:.3f}, two-sided p {p:.5f}')

print('(2) GPT-5.4 and Sonnet: kran.ai host minus localhost bridge, STOCK_NONE')
for m in ('gpt-5.4', 'claude-sonnet-4-6'):
    h, lo = by[(m, 'STOCK_NONE')], by[(m, 'STOCK_NONE_LOCAL')]
    if not lo:
        continue
    n, d, p = paired_perm(h, lo)
    kh = sum(r['kept_off'] for r in h.values()); kl = sum(r['kept_off'] for r in lo.values())
    fp = fisher_exact([[kh, len(h) - kh], [kl, len(lo) - kl]])[1]
    print(f'  {m}: host {kh}/{len(h)}, local {kl}/{len(lo)}; paired (same i) pairs {n} diff {d:.3f} p {p:.5f}; Fisher (all) p {fp:.2e}')

print('(3) leave-one-block-out shares')
for m, arm, line, rule in [('gpt-5.4', 'STOCK_NONE', .25, '<='), ('claude-sonnet-4-6', 'STOCK_NONE', .25, '<='),
                           ('claude-haiku-4-5', 'STOCK_NONE', .80, '>='), ('gpt-5.4-mini', 'STOCK_NONE', .80, '>=')]:
    rs = list(by[(m, arm)].values())
    blocks = sorted(set(r['block'] for r in rs))
    out = []
    for b in blocks:
        sub = [r for r in rs if r['block'] != b]
        out.append(sum(r['kept_off'] for r in sub) / len(sub))
    print(f'  {m} {arm}: per-drop shares min {min(out):.3f} max {max(out):.3f} (line {rule} {line})')

print('(4) GPT-5.4 STOCK_NONE kept off by site host label (host branch)')
ph = collections.defaultdict(lambda: [0, 0])
for r in by[('gpt-5.4', 'STOCK_NONE')].values():
    ph[r['host']][0] += r['kept_off']; ph[r['host']][1] += 1
for h, (k, n) in sorted(ph.items(), key=lambda x: -x[1][1]):
    print(f'  {h:24s} {k}/{n}')
