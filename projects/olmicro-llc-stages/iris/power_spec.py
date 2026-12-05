"""Power of the frozen rule under PREREG 2(6) power-check spec (no trend, sigma=1), for amplitude A in sigmas."""
import numpy as np, itertools
from null_exact import SETS, hits
idx = np.arange(39)
def cps(x):
    d = np.abs(x[2:] - 2 * x[1:-1] + x[:-2]); pos = np.arange(1, 38); chosen = []; d = d.copy()
    while len(chosen) < 3:
        j = int(np.argmax(d)); c = pos[j]; chosen.append(c)
        for k in (j - 1, j, j + 1):
            if 0 <= k < len(d): d[k] = -np.inf
    return chosen
def ptab(E):
    H = np.array([hits(c, E) for c in SETS]); return {h: np.mean(H >= h) for h in range(0, 4)}
def shape(name, e):
    if name == "step": return (idx >= e).astype(float)
    if name == "kink": return np.maximum(0, idx - e).astype(float)
    return np.where(idx <= e - 1, 0, np.where(idx == e, 0.5, 1.0))
rng = np.random.default_rng(0)
for E in ([5], [2], [2, 10, 20]):
    P = ptab(E)
    for A in (3, 5):
        row = []
        for nm in ("step", "kink", "ramp"):
            s = sum(shape(nm, e) for e in E); ok = 0
            for _ in range(2000):
                x = A * s + rng.normal(size=39); h = hits(cps(x), E); ok += P[h] < 0.05 if h > 0 else 0
            row.append(f"{nm} {ok/2000:.3f}")
        print(f"E={E} A={A}sigma: " + "  ".join(row))
