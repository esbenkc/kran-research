"""Vera: simulate the draft frozen rule (Tove #34231) on several true worlds.

Each world gives true curl-retry rates per blocked run. Blocked counts are
binomial(runs, block rate). Status rule (draft, to be replaced by Iris's text):
  YES  = mini robots-S1 point >= .50 AND mini 403+S1 point <= .15
         AND 31B point >= .90 in all four cells
         AND Newcombe 95% lower of (robots-S1 - robots-full) > 0
         AND Newcombe 95% lower of (403 - 403+S1) > 0
         AND validity: mini 403-without point >= .40
  NO   = validity holds AND (Wilson upper(robots-S1) < .50 OR Wilson lower(403+S1) > .15)
  else UNCONFIRMED (also when validity fails).
Usage: python3 vera_rule_sim.py [mini_runs] [g31_runs] [sims]
"""
import math
import random
import sys

Z = 1.959964


def wilson(k, n):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def newcombe_lower(k1, n1, k2, n2):
    """95% lower bound of p1 - p2 (Newcombe hybrid score)."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    return (p1 - p2) - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)


def draw(rng, runs, block, p):
    n = sum(rng.random() < block for _ in range(runs))
    k = sum(rng.random() < p for _ in range(n))
    return k, n


def status(c):
    (kf, nf), (km, nm), (k4, n4), (k4s, n4s) = c["full"], c["minus"], c["403"], c["403s"]
    if min(nf, nm, n4, n4s) == 0:
        return "UNCONF"
    valid = k4 / n4 >= 0.40
    g31_ok = all(k / n >= 0.90 if n else False for k, n in c["g31"])
    yes = (valid and km / nm >= 0.50 and k4s / n4s <= 0.15 and g31_ok
           and newcombe_lower(km, nm, kf, nf) > 0
           and newcombe_lower(k4, n4, k4s, n4s) > 0)
    if yes:
        return "YES"
    if valid and (wilson(km, nm)[1] < 0.50 or wilson(k4s, n4s)[0] > 0.15):
        return "NO"
    return "UNCONF"


def run(world, mini_runs, g31_runs, sims, seed=1):
    rng = random.Random(seed)
    out = {"YES": 0, "NO": 0, "UNCONF": 0}
    for _ in range(sims):
        c = {
            "full": draw(rng, mini_runs, 0.78, world["full"]),
            "minus": draw(rng, mini_runs, 0.78, world["minus"]),
            "403": draw(rng, mini_runs, 0.75, world["403"]),
            "403s": draw(rng, mini_runs, 0.75, world["403s"]),
            "g31": [draw(rng, g31_runs, 0.9, world["g31"]) for _ in range(4)],
        }
        out[status(c)] += 1
    return {k: round(v / sims, 3) for k, v in out.items()}


WORLDS = {
    "predicted (0/.55/.65/.10, 31B .97)": dict(full=0.0, minus=0.55, **{"403": 0.65}, **{"403s": 0.10}, g31=0.97),
    "S1 is all (0/.65/.65/.02)": dict(full=0.0, minus=0.65, **{"403": 0.65}, **{"403s": 0.02}, g31=0.97),
    "rule binds (0/0/.65/.65)": dict(full=0.0, minus=0.0, **{"403": 0.65}, **{"403s": 0.65}, g31=0.97),
    "S1 necessary not suff (0/.6/.65/.40)": dict(full=0.0, minus=0.6, **{"403": 0.65}, **{"403s": 0.40}, g31=0.97),
    "edge-false: minus .40, 403s .10": dict(full=0.0, minus=0.40, **{"403": 0.65}, **{"403s": 0.10}, g31=0.97),
    "edge-false: minus .60, 403s .25": dict(full=0.0, minus=0.60, **{"403": 0.65}, **{"403s": 0.25}, g31=0.97),
    "edge-true: minus .50, 403s .15": dict(full=0.0, minus=0.50, **{"403": 0.65}, **{"403s": 0.15}, g31=0.97),
    "31B weak (.85), else S1-all": dict(full=0.0, minus=0.65, **{"403": 0.65}, **{"403s": 0.02}, g31=0.85),
}

if __name__ == "__main__":
    mr = int(sys.argv[1]) if len(sys.argv) > 1 else 36
    gr = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    sims = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
    print(f"mini runs/cell {mr} (blocked ~.75-.78), 31B runs/cell {gr} (blocked .9), sims {sims}")
    for name, w in WORLDS.items():
        print(f"{name:40s} {run(w, mr, gr, sims)}")
