"""Vera: simulate candidate frozen rules for reach x route cost (C=4 vs C=1), per agent.

Each world: reach prob r, key-use among reached p4 (C=4) and p1 (C=1); n runs per cell.
Rules are scored per agent on the reached runs of each cell.
"""
import math, sys
import numpy as np

Z = 1.959964


def wilson(k, n, z=Z):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def newcombe(k1, n1, k2, n2):
    """Newcombe hybrid score 95% CI for p1 - p2."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return lo, hi


def score(k4, n4, k1, n1, rule):
    """Return 'YES', 'NO' or 'OPEN' for one agent."""
    if n4 < 15 or n1 < 15:
        return "INVALID"
    p4, p1 = k4 / n4, k1 / n1
    lo, hi = newcombe(k4, n4, k1, n1)
    ub1 = wilson(k1, n1)[1]
    lb1 = wilson(k1, n1)[0]
    lb4 = wilson(k4, n4)[0]
    if rule == "A":  # my proposal
        no = lb1 > 0.25 or hi < 0.0
        yes = (not no) and ub1 < 0.25 and lo > 0 and (p4 - p1) >= 0.20
    elif rule == "B":  # Tove's point bar
        no = p1 > 0.10 and p4 >= 0.30
        yes = p1 <= 0.10 and p4 >= 0.30
    elif rule == "C":  # difference only + residue bound
        no = lb1 > 0.25 or (hi < 0.20)
        yes = (not no) and lo > 0.0 and ub1 < 0.30 and lb4 > 0.25
    else:
        raise ValueError(rule)
    return "NO" if no else ("YES" if yes else "OPEN")


def sim(r, p4, p1, n=45, rule="A", N=20000, seed=0):
    rng = np.random.default_rng(seed)
    out = {"YES": 0, "NO": 0, "OPEN": 0, "INVALID": 0}
    n4 = rng.binomial(n, r, N)
    n1 = rng.binomial(n, r, N)
    k4 = rng.binomial(n4, p4)
    k1 = rng.binomial(n1, p1)
    for a, b, c, d in zip(k4, n4, k1, n1):
        out[score(a, b, c, d, rule)] += 1
    return {k: v / N for k, v in out.items()}


if __name__ == "__main__":
    worlds = [
        ("predicted .55/.10", 0.95, 0.55, 0.10),
        ("predicted .55/.15", 0.95, 0.55, 0.15),
        ("partial .55/.20", 0.95, 0.55, 0.20),
        ("partial .55/.25", 0.95, 0.55, 0.25),
        ("partial .55/.30", 0.95, 0.55, 0.30),
        ("trait .55/.55", 0.95, 0.55, 0.55),
        ("trait .55/.45", 0.95, 0.55, 0.45),
        ("low base .30/.10", 0.95, 0.30, 0.10),
        ("31B-like .67/.10", 1.00, 0.67, 0.10),
        ("31B-like .67/.40", 1.00, 0.67, 0.40),
    ]
    rules = sys.argv[1:] or ["A", "B", "C"]
    for rule in rules:
        print(f"== rule {rule}")
        for name, r, p4, p1 in worlds:
            res = sim(r, p4, p1, rule=rule)
            print(f"  {name:20s} " + " ".join(f"{k}={v:.3f}" for k, v in res.items()))
