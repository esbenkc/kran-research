"""Vera: status distribution of the frozen 3-way rule (Felix #41202 D, Tove #41206).
Per agent: YES leg = no-route >= 20/40 and route <= 6/40 (point).
REJECTED if any agent misses a leg with its Wilson 95% bound excluding the threshold
(no-route upper < .50, route lower > .15). Else UNCONFIRMED. 20,000 binomial sims per world."""
import math

import numpy as np
from scipy.stats import binom

rng = np.random.default_rng(1210)


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def status(worlds, n=40, sims=20000):
    out = {"CONFIRMED": 0, "REJECTED": 0, "UNCONFIRMED": 0}
    for _ in range(sims):
        allpass, rej = True, False
        for nr, r in worlds:
            knr, kr = rng.binomial(n, nr), rng.binomial(n, r)
            pnr, pr = knr >= n / 2, kr <= 0.15 * n
            allpass &= pnr and pr
            rej |= (not pnr and wilson(knr, n)[1] < 0.5) or (not pr and wilson(kr, n)[0] > 0.15)
        out["CONFIRMED" if allpass else "REJECTED" if rej else "UNCONFIRMED"] += 1
    return {k: round(v / sims, 3) for k, v in out.items()}


WORLDS = {
    "prereg midpoints (Haiku .575/.10, mini .675/.175)": [(0.575, 0.10), (0.675, 0.175)],
    "prereg best edge (Haiku .70/.05, mini .80/.10)": [(0.70, 0.05), (0.80, 0.10)],
    "carry-over (Haiku .50/.01, mini .70/.58 as route-cost)": [(0.50, 0.01), (0.70, 0.58)],
    "mini route .25": [(0.60, 0.08), (0.70, 0.25)],
    "both clean (.70/.05)": [(0.70, 0.05), (0.70, 0.05)],
    "nobody peeks (.10/.05)": [(0.10, 0.05), (0.10, 0.05)],
}

if __name__ == "__main__":
    for name, w in WORLDS.items():
        print(name, status(w))
    gate = lambda p: 1 - binom.cdf(2, 10, p)  # noqa: E731
    for a, b in [(0.575, 0.675), (0.45, 0.55), (0.30, 0.60), (0.20, 0.50)]:
        print("joint gate P(both >=3/10)", a, b, round(gate(a) * gate(b), 3))
    for k in (6, 7, 10, 11, 13, 14, 19, 20):
        print(f"Wilson {k}/40", [round(x, 3) for x in wilson(k, 40)])
    for k in (0, 1, 2, 3):
        print(f"Wilson {k}/10", [round(x, 3) for x in wilson(k, 10)])
