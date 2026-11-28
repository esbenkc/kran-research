"""Vera: rebuild the 8B cue-size law T = c * share^b from cue-size-law-8b-rep raw run files.
Own code. Reads git objects of origin/swarm/theory-1120-cue-size-law-8b-rep (data/runs/m8_k*_s*.json).
T = first eval t (dev_curve + dense_curve merged) with D(t) >= 0.10 and D(next eval) >= 0.10, D = gap - gap0.
Per-seed OLS of ln T on ln share; mean of seed fits; seed-level t-interval; prediction helper."""
import json, subprocess, sys
import numpy as np
from scipy import stats

B = "origin/swarm/theory-1120-cue-size-law-8b-rep"
P = "projects/cue-size-law-8b-rep/data/runs"
REPO = "/Users/esben/work/theory-1128-written-tell-law/kran-research"


def load(name):
    out = subprocess.run(["git", "-C", REPO, "show", f"{B}:{P}/{name}.json"], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def T_of(d):
    pts = {}
    for c in d.get("dev_curve", []) + d.get("dense_curve", []):
        pts[c["step"]] = c["gap"]
    steps = sorted(pts)
    g0 = d["gap0"]
    D = [pts[s] - g0 for s in steps]
    for i in range(len(steps) - 1):
        if D[i] >= 0.10 and D[i + 1] >= 0.10:
            return steps[i], steps
    return None, steps


rows = []
for s in (5, 6, 7):
    for k in range(6):
        d = load(f"m8_k{k}_s{s}")
        T, steps = T_of(d)
        rows.append(dict(seed=s, k=k, share=d["share"], gap0=d["gap0"], T_mine=T, T_file=d.get("T"), T_dense=d.get("T_dense"),
                         grid=steps[:6]))
for r in rows:
    print(r)

fits = {}
for s in (5, 6, 7):
    rr = [r for r in rows if r["seed"] == s and r["T_mine"] and abs(r["gap0"]) < 0.02]
    x = np.log([r["share"] for r in rr]); y = np.log([r["T_mine"] for r in rr])
    b, a = np.polyfit(x, y, 1)
    fits[s] = (b, a)
    print(f"seed {s}: n={len(rr)} slope {b:.4f} ln c {a:.4f} c {np.exp(a):.4f}")
bs = np.array([f[0] for f in fits.values()]); as_ = np.array([f[1] for f in fits.values()])
tq = stats.t.ppf(0.975, len(bs) - 1)
print(f"mean slope {bs.mean():.4f} [{bs.mean()-tq*bs.std(ddof=1)/np.sqrt(3):.4f}, {bs.mean()+tq*bs.std(ddof=1)/np.sqrt(3):.4f}]")
print(f"mean ln c {as_.mean():.4f} -> c {np.exp(as_.mean()):.4f}; per halving x{2**(-bs.mean()):.3f}")


def pred(share):
    """mean-of-seed-fits prediction and the spread of the 3 per-seed predictions"""
    per = [np.exp(a) * share ** b for b, a in fits.values()]
    return float(np.exp(as_.mean()) * share ** bs.mean()), per


for sh in (0.00171, 0.005, 0.01, 0.0342, 0.0547, 0.1, 0.2):
    p, per = pred(sh)
    print(f"share {sh*100:.3f}%: T_pred {p:.1f}  per-seed {[round(v,1) for v in per]}")
json.dump(dict(rows=rows, fits={str(k): v for k, v in fits.items()}, mean_slope=bs.mean(), mean_lnc=as_.mean()),
          open(__file__.replace(".py", ".json"), "w"), indent=1, default=float)
