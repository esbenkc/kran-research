"""Iris ex-ante call (posted before any onset of this run is read): combine a slower clock and a lower plateau.
Model: R_a(t) = r(a) * R_0(t * (1 - a)^x), R_0 = a parent k2 seed's own log-odds rise (runs_e1, linear interpolation
between the 8-update checks), r(a) = the fixed-point plateau ratio (PREREG s1). Onset = the v2 rule on the
8-update grid. x = 0 (plateau only), 0.85 (AdamW halving cost x1.8), 0.9556 (law exponent), 1 (the frozen formula).
"""
import os, json, subprocess, numpy as np
BR = "origin/swarm/theory-1205-remove-or-hide"; P = "projects/remove-or-hide-8b/data/runs_e1/"
D = os.path.dirname(os.path.abspath(__file__))
lg = lambda p: np.log(p / (1 - p))
r = {0: 1.0, 1/8: 0.907, 1/4: 0.812, 1/2: 0.602, 2/3: 0.432}
H = {0: 320, 1/8: 184, 1/4: 216, 1/2: 320, 2/3: 472}
band = {a: (78.6 / (1 - a) / 2, 2 * 78.6 / (1 - a)) for a in r}
def onset(ts, v, thr=0.5):
    for i in range(len(ts) - 1):
        if v[i] >= thr and v[i + 1] >= thr:
            return int(ts[i])
    return None
out = {}
for s in (5, 6, 7):
    c = sorted(json.loads(subprocess.run(["git", "-C", D, "show", f"{BR}:{P}cue_k2_s{s}.json"], capture_output=True,
                                         text=True, check=True).stdout)["curve"], key=lambda q: q["t"])
    t0 = np.array([q["t"] for q in c], float)
    R0 = np.array([lg(q["pu_dev"]) - lg(q["pw_dev"]) for q in c]); R0 -= R0[0]
    for x in (0, 0.85, 0.9556, 1.0):
        for a in r:
            grid = np.arange(0, H[a] + 1, 8, dtype=float)
            v = r[a] * np.interp(grid * (1 - a) ** x, t0, R0)
            out.setdefault(f"x={x}", {}).setdefault(str(round(a, 3)), []).append(onset(grid, v))
for x, row in out.items():
    print(x, {a: (o, "in" if all(oo is not None and band[float(a) if a != '0.667' else 2/3][0] <= oo <= band[float(a) if a != '0.667' else 2/3][1] for oo in o) else "OUT") for a, o in row.items()})
json.dump(out, open(os.path.join(D, "exante_call.json"), "w"), indent=1)
