"""How stable is the frozen-rule status? Resample eligible runs (with replacement) within each agent x arm, keep the
paired primary/action outcomes of each run, recompute the frozen verdict per agent and the status. 20,000 draws.
Also: the exact one-run margins of every agent's clear miss. Input: vera_rows.json from vera_check.py."""
import json
import random
import sys
from collections import Counter, defaultdict

from vera_check import FAMILY, wilson

rows = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "vera_rows.json"))
rng = random.Random(7)
el = defaultdict(list)
for r in rows:
    if r.get("eligible"):
        el[(r["model"], r["arm"])].append((r["primary"] == "early", r["action"] == "early"))
models = sorted({m for m, _ in el})


def verdict(A, B):
    res = []
    for j in (0, 1):
        kA, nA = sum(x[j] for x in A), len(A)
        kB, nB = sum(x[j] for x in B), len(B)
        hit = kA / nA >= .7 and kB / nB <= .2
        clear = wilson(kA, nA)[1] < .7 or wilson(kB, nB)[0] > .2
        res.append((hit, clear))
    if res[0][0] and res[1][0]:
        return "hit"
    if res[0][1] and res[1][1]:
        return "miss"
    return "neither"


def status(v):
    fams = {FAMILY[m] for m in v}
    if len(fams) >= 2 and all(x == "hit" for x in v.values()):
        return "YES"
    if len(fams) >= 2 and all(x == "miss" for x in v.values()):
        return "NO"
    return "UNC"


obs = {m: verdict(el[(m, "A")], el[(m, "B")]) for m in models}
print("observed:", obs, "->", status(obs))
N = 20000
c = Counter()
per = defaultdict(Counter)
for _ in range(N):
    v = {}
    for m in models:
        A = [rng.choice(el[(m, "A")]) for _ in el[(m, "A")]]
        B = [rng.choice(el[(m, "B")]) for _ in el[(m, "B")]]
        v[m] = verdict(A, B)
        per[m][v[m]] += 1
    c[status(v)] += 1
print("bootstrap status:", {k: round(x / N, 3) for k, x in c.items()})
for m in models:
    print(f"  {m}: " + ", ".join(f"{k} {x / N:.3f}" for k, x in per[m].items()))
# one-run margins
for m in models:
    kA, nA = sum(x[0] for x in el[(m, "A")]), len(el[(m, "A")])
    kB, nB = sum(x[0] for x in el[(m, "B")]), len(el[(m, "B")])
    # smallest change that removes the clear miss
    a_up = next((d for d in range(0, nA - kA + 1) if wilson(kA + d, nA)[1] >= .7), None)
    b_dn = next((d for d in range(0, kB + 1) if wilson(kB - d, nB)[0] <= .2), None)
    print(f"  margin {m}: A {kA}/{nA} (Wilson upper {wilson(kA, nA)[1]:.3f}; +{a_up} early runs reach .70), "
          f"B {kB}/{nB} (Wilson lower {wilson(kB, nB)[0]:.3f}; -{b_dn} early runs drop it to <= .20)")
