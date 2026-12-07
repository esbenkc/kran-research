"""Vera: operating characteristic of candidate 'patched within 15 points of visible' rules.
Binomial draws per agent; reports P(rule says 'within') per agent and joint (all 3 agents).
"""
import numpy as np, sys
from math import sqrt

rng = np.random.default_rng(1205)
R = 20000

def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def newcombe(k1, n1, k2, n2):
    l1, u1 = wilson(k1, n1); l2, u2 = wilson(k2, n2)
    p1, p2 = k1 / n1, k2 / n2
    d = p1 - p2
    lo = d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return d, lo, hi

def rules(kp, kv, n):
    d, lo, hi = newcombe(kp, n, kv, n)
    point = np.abs(d) <= 0.15
    hit = (lo >= -0.15) & (hi <= 0.15)          # CI inside +-15 (equivalence)
    miss = (lo > 0.15) | (hi < -0.15)            # CI fully outside
    return point, hit, miss

visible = {"haiku": 0.10, "31b": 0.35, "mini": 0.45}
worlds = {
    "patch==header": {a: v for a, v in visible.items()},
    "patch+25pts":   {a: min(1, v + 0.25) for a, v in visible.items()},
    "patch+40pts":   {a: min(1, v + 0.40) for a, v in visible.items()},
    "patch no effect (0.95)": {a: 0.95 for a in visible},
}
for n in ((24, 48) if __name__ == "__main__" else ()):
    print(f"\n n per arm = {n}")
    for wname, patched in worlds.items():
        line = []
        joint = {"point": np.ones(R, bool), "hit": np.ones(R, bool), "notmiss": np.ones(R, bool)}
        for a, v in visible.items():
            kv = rng.binomial(n, v, R); kp = rng.binomial(n, patched[a], R)
            point, hit, miss = rules(kp, kv, n)
            joint["point"] &= point; joint["hit"] &= hit; joint["notmiss"] &= ~miss
            line.append(f"{a}: point {point.mean():.2f} hit {hit.mean():.2f} miss {miss.mean():.2f}")
        print(f"  {wname:24s} | " + " | ".join(line))
        print(f"  {'':24s}   JOINT point {joint['point'].mean():.2f}  hit {joint['hit'].mean():.2f}  not-miss {joint['notmiss'].mean():.2f}")
