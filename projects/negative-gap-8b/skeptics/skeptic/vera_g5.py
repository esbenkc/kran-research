"""Vera: frozen gate G5 (PREREG 'G5 NOISE CHECK') rebuilt from data/runs/conly_s{5,6,7}.json.
Per C-ONLY seed: L_B(t) = dev-mean logit gap (my own from p_off, p_B) at checks 192..256; residuals after a per-seed
least-squares line; pooled per-check sd (plain and dof-corrected) and lag-1 rho; then the vera_margin2.py window
simulation (mean of 4 checks, t0 exact) gives P(>= 4 of 5 seeds above +0.20 | no effect). Cap if > 5%.
"""
import json, math, sys
from pathlib import Path

import numpy as np

PROJ = Path(sys.argv[1] if len(sys.argv) > 1 else
            "/Users/esben/work/theory-1218-negative-gap/kran-research/projects/negative-gap-8b")


def lg(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p) - np.log1p(-p)


res, lag = [], []
for s in (5, 6, 7):
    f = PROJ / "data" / "runs" / f"conly_s{s}.json"
    if not f.exists():
        print(f"conly_s{s}: missing"); continue
    rec = json.load(open(f))
    pts = sorted((e["t"], float((lg(e["p_off"]) - lg(e["p_B"])).mean())) for e in rec["curve"] if 192 <= e["t"] <= 256)
    t = np.array([p[0] for p in pts], float); y = np.array([p[1] for p in pts])
    A = np.vstack([t, np.ones_like(t)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ coef
    res.append(r); lag.append((r[:-1], r[1:]))
    print(f"conly_s{s}: n={len(t)} checks {t.min():.0f}-{t.max():.0f}, slope {coef[0]:+.5f}/update, resid sd {r.std():.3f}")
R = np.concatenate(res)
sd_plain = float(R.std()); sd_dof = float(math.sqrt((R ** 2).sum() / (len(R) - 2 * len(res))))
x0 = np.concatenate([a for a, _ in lag]); x1 = np.concatenate([b for _, b in lag])
rho = float((x0 * x1).sum() / math.sqrt((x0 ** 2).sum() * (x1 ** 2).sum()))
print(f"pooled per-check sd {sd_plain:.3f} (dof-corrected {sd_dof:.3f}), lag-1 rho {rho:+.3f}, n={len(R)}")

rng = np.random.default_rng(11)


def winsd(sd, rho, n=400000):
    e = np.empty((n, 4)); e[:, 0] = rng.normal(0, sd, n)
    for k in range(1, 4):
        e[:, k] = rho * e[:, k - 1] + math.sqrt(1 - rho ** 2) * rng.normal(0, sd, n)
    return e.mean(1)


p45 = lambda p: 5 * p ** 4 * (1 - p) + p ** 5
for lab, sd in (("plain", sd_plain), ("dof", sd_dof)):
    E = winsd(sd, rho)
    P = p45((E > 0.20).mean())
    print(f"G5 [{lab} sd {sd:.3f}, rho {rho:+.3f}]: window sd {E.std():.3f}; P(>=4/5 above +0.20 | no effect) = {P:.4f}"
          f" -> {'PASS' if P <= 0.05 else 'CAP at UNCONFIRMED'}")
