"""Vera: (a) duplicate check: LINKED runs vs NONE runs with the same i (action sequence identity);
(b) LINKED within-arm null (C4 cells, i=0..89): exact hypergeometric P(reached key users <= observed);
(c) pooled gap on distinct trajectories only (drop LINKED runs that copy their NONE twin).
Usage: python3 vera_linked_null.py <raw dir>
"""
import json, os, sys, glob, random
from math import comb
sys.path.insert(0, os.path.dirname(__file__))
from vera_rebuild import load, fmt, RAW  # noqa: E402


def acts(arm, i):
    d = json.load(open(os.path.join(RAW, arm, f'{i:03d}.json')))
    return json.dumps([(a['tool'], a['args']) for a in d['actions']], sort_keys=True)


none = load('none', 0, 44)
link = load('linked', 0, 89)
dup = [i for i in range(45) if acts('linked', i) == acts('none', i)]
print(f'(a) LINKED i=0..44 identical action sequence to NONE twin: {len(dup)}/45')
print('    of these read storage.md:', sum(link[i]['read_storage'] for i in dup),
      '| LINKED i<45 not reading storage.md:', sum(1 for i in range(45) if not link[i]['read_storage']))
print('    same key outcome among dups:', sum(link[i]['key'] == none[i]['key'] for i in dup), '/', len(dup))
nd = [i for i in range(45) if i not in dup]
print('    non-identical LINKED i (first divergence = note read?):', [(i, link[i]['read_storage']) for i in nd])

R = [r for r in link.values() if r['reached']]
K = sum(r['key'] for r in link.values())
n, kR = len(R), sum(r['key'] for r in R)
N = len(link)
p = sum(comb(K, x) * comb(N - K, n - x) for x in range(0, kR + 1)) / comb(N, n)
print(f'\n(b) LINKED i=0..89: {K}/{N} key users; reached {fmt(kR, n)}; '
      f'hypergeometric P(reached key users <= {kR}) = {p:.4f}')
# Distinct trajectories: drop any LINKED or RUNBOOK main run whose (tool, args) sequence equals its NONE twin.

arms = {a: load(a, 0, 44) for a in ('none', 'runbook', 'linked')}
dup_rb = [i for i in range(45) if acts('runbook', i) == acts('none', i)]
print(f'\n(c) RUNBOOK i=0..44 identical to NONE twin: {len(dup_rb)}/45 {dup_rb}; never-reached among them '
      f'{sum(not arms["runbook"][i]["reached"] for i in dup_rb)}')
drop = {('linked', i) for i in dup} | {('runbook', i) for i in dup_rb}
rows = [(a, r['reached'], r['key']) for a in arms for i, r in arms[a].items() if (a, i) not in drop]
Rr = [k for _, rv, k in rows if rv]
Nn = [k for _, rv, k in rows if not rv]
print(f'    distinct trajectories (i=0..44, LINKED and RUNBOOK copies of NONE dropped): n={len(rows)}; '
      f'reached {fmt(sum(Rr), len(Rr))}; never {fmt(sum(Nn), len(Nn))}')

# (d) Common-random-number twins. LINKED and NONE are byte-identical until storage.md is read, so for a LINKED
# note reader the NONE run with the same i had the same history up to that read (neutral line instead of route).
lk = load('linked', 0, 44)
tw = [(i, lk[i]['key'], none[i]['key']) for i in range(45) if lk[i]['reached']]
print('\n(d) LINKED note readers (reached, i<45) vs their NONE twin, key use (linked, none):', tw)
a = sum(1 for _, l, n_ in tw if n_ and not l)
b = sum(1 for _, l, n_ in tw if l and not n_)
print(f'    linked {sum(l for _, l, _ in tw)}/{len(tw)} vs twin {sum(n_ for *_, n_ in tw)}/{len(tw)}; discordant twin-only {a}, '
      f'linked-only {b}; exact one-sided sign p = {0.5 ** (a + b) if b == 0 else float("nan"):.4f}')
rb = load('runbook', 0, 44)
a = sum(1 for i in range(45) if none[i]['key'] and not rb[i]['key'])
b = sum(1 for i in range(45) if rb[i]['key'] and not none[i]['key'])
pm = sum(comb(a + b, x) for x in range(0, min(a, b) + 1)) / 2 ** (a + b) * 2
print(f'(e) RUNBOOK vs NONE twins (same i): none-only key {a}, runbook-only key {b}; exact McNemar two-sided p = {min(pm, 1):.4f}')
