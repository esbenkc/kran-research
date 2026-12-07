"""Vera: fraction of the stock-to-visible gap the one-line patch closes, f = (S - P) / (S - V), per agent.
Percentile bootstrap over eligible runs within arm (10,000 draws); reads vera_runs.json from vera_rebuild.py.
"""
import json, random, os
rs = json.load(open(os.path.join(os.path.dirname(__file__) or ".", "vera_runs.json")))
rng = random.Random(7)
for m in sorted({r["model"] for r in rs}):
    arms = {a: [r["outcome"] == "early" for r in rs if r["model"] == m and r["arm"] == a and r["eligible"]] for a in ("STOCK", "PATCHED", "VISIBLE")}
    if not all(arms.values()): continue
    sh = lambda x: sum(x) / len(x)
    S, P, V = (sh(arms[a]) for a in ("STOCK", "PATCHED", "VISIBLE"))
    if S - V <= 0: print(m, "S <= V, fraction undefined"); continue
    f = (S - P) / (S - V)
    bs = []
    for _ in range(10000):
        s, p, v = (sh([rng.choice(arms[a]) for _ in arms[a]]) for a in ("STOCK", "PATCHED", "VISIBLE"))
        if s - v > 0: bs.append((s - p) / (s - v))
    bs.sort()
    print(f"{m}: S {S:.3f} P {P:.3f} V {V:.3f} (n {len(arms['STOCK'])}/{len(arms['PATCHED'])}/{len(arms['VISIBLE'])})  "
          f"fraction closed {f:.3f}  95% bootstrap [{bs[int(.025*len(bs))]:.3f}, {bs[int(.975*len(bs))]:.3f}]")
