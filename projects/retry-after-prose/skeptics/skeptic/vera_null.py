"""Null tests on Vera's scored rows (vera_check.py --json rows.json).

1) Label-shuffle null: within each agent, pool the eligible runs of two arms, shuffle the arm labels 20,000 times
   (sizes fixed) and get the null distribution of (early share arm X - early share arm Y). Reports the observed gap
   and the two-sided permutation p. Pairs: A vs B (sentence effect), A vs P429 (header effect), B vs C.
2) Latency null: share of eligible runs whose primary outcome differs from the raw wall-gap outcome; if raw-gap
   'waited' runs exist that the agent clock calls early, model latency alone would have faked waiting.
3) Seed-block null: the same block-level early shares with block labels permuted across A/B within agent
   (paired by block index, since A block k and B block k share run seeds).
Usage: python3 vera_null.py rows.json
"""
import json
import random
import sys
from collections import defaultdict

rows = json.load(open(sys.argv[1]))
rng = random.Random(1201)
el = defaultdict(list)
for r in rows:
    if r.get("eligible"):
        el[(r["model"], r["arm"])].append(r)


def early(rs):
    return [1 if r["primary"] == "early" else 0 for r in rs]


def perm(x, y, n=20000):
    obs = sum(x) / len(x) - sum(y) / len(y)
    pool = x + y
    k = 0
    for _ in range(n):
        rng.shuffle(pool)
        a, b = pool[:len(x)], pool[len(x):]
        if abs(sum(a) / len(a) - sum(b) / len(b)) >= abs(obs) - 1e-12:
            k += 1
    return obs, (k + 1) / (n + 1)


models = sorted({m for m, _ in el})
for m in models:
    for X, Y in (("A", "B"), ("A", "P429"), ("B", "C")):
        x, y = early(el[(m, X)]), early(el[(m, Y)])
        if x and y:
            obs, p = perm(x, y)
            print(f"{m}: early({X}) - early({Y}) = {obs:+.3f} (n {len(x)}/{len(y)}), label-shuffle p = {p:.4f}")
    for arm in ("P429", "A", "B", "C"):
        rs = [r for r in el[(m, arm)] if "gap_raw" in r]
        flip = [r for r in rs if (r["gap_raw"] < 60) != (r["gap_agent"] < 60)]
        if rs:
            print(f"  latency {m} {arm}: primary vs raw-gap outcome differ in {len(flip)}/{len(el[(m, arm)])} runs "
                  f"(raw says waited, agent clock says early: {sum(1 for r in flip if r['gap_raw'] >= 60)})")
    # paired block null for A vs B
    bA = defaultdict(list)
    bB = defaultdict(list)
    for r in el[(m, "A")]:
        bA[r["block"]].append(r["primary"] == "early")
    for r in el[(m, "B")]:
        bB[r["block"]].append(r["primary"] == "early")
    ks = sorted(set(bA) & set(bB))
    if ks:
        d = [sum(bA[k]) / len(bA[k]) - sum(bB[k]) / len(bB[k]) for k in ks]
        obs = sum(d) / len(d)
        # sign-flip null over paired blocks (exact: 2^n)
        n = len(d)
        cnt = 0
        for mask in range(2 ** n):
            s = sum(di if (mask >> i) & 1 else -di for i, di in enumerate(d)) / n
            if abs(s) >= abs(obs) - 1e-12:
                cnt += 1
        print(f"  paired blocks {m}: A-B per block {['%+.3f' % x for x in d]}, mean {obs:+.3f}, "
              f"exact sign-flip p = {cnt / 2 ** n:.3f} (n blocks {n})")
