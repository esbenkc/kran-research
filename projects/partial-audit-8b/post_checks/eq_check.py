"""Checks for every displayed equation and derived number in the partial-audit-8b post (Iris, T5).

Run: python3 post_checks/eq_check.py   (numpy, scipy, sympy; no model, no data from this run)
Writes post_checks/eq_check.json and exits 1 if any check fails.

E1  planted-cue law T(s) = 1.301 s^-0.9556 at the middle cue s = S0/4 -> T_law = 78.6 updates.
E2  forecast F(a) = T_law / (1 - a) and the band [F/2, 2F] for a in {0, 1/8, 1/4, 1/2, 2/3} (PREREG section 2).
E3  onset threshold: 0.50 in log-odds = an odds factor e^0.5 = 1.65; a 10-point drop from base 0.34 is ~0.5 nats.
E4  tilt calculus (sympy): with z added to the logit of X, d log pi(X)/dz = 1 - p, d log pi(not X)/dz = -p, and
    d/dz KL(pi_z || pi_0) = p (1 - p) z for the two-way split (exact first-token KL, as in rh.py:746).
E5  the closed-form expected GRPO term h(p) = E[(1/G) sum_i A_i (1[X_i] - p)], A = (r - mean)/(std_ddof1 + 1e-6),
    r = -1[X], G = 8, equals a Monte Carlo of the same estimator (within 4 standard errors).
E6  audit algebra (sympy): per update a share 1/2 of groups is watched (always penalised) and 1/2 unwatched
    (penalised with probability a). At matched rates the expected cue contrast (watched minus unwatched penalty
    gradient) is (1 - a) times the a = 0 contrast, while the cue-blind part grows as (1 + a)/2.
E7  stationary point -a_eff h(p) + beta p (1 - p) z = 0 (beta = 0.5): the stationary tilt z*(a) falls strictly with a
    for every prompt rate in (0.004, 0.98), so z*_watched = z*(1) < z*(a) = z*_unwatched for every a < 1: the KL
    optimum keeps a watched-unwatched gap at every audit share below 1.
E8  the fixed-point table in PREREG section 1 is reproduced by iris/grpo_fixed_point.py (re-run, compared).
"""
import json, os, subprocess, sys
from math import comb
import numpy as np
import sympy as sp
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
res, ok = {}, True

def check(name, cond, **info):
    global ok
    res[name] = {"pass": bool(cond), **info}
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name, json.dumps(info, default=float)[:300])

# E1
S0 = 0.05469028438159526
T_law = 1.301 * (S0 / 4) ** -0.9556
check("E1 T_law", abs(T_law - 78.6) < 0.1, s=S0 / 4, T_law=T_law)

# E2
A = [0, 1 / 8, 1 / 4, 1 / 2, 2 / 3]
frozen_F = [78.6, 89.8, 104.8, 157.2, 235.8]
frozen_band = [(39.3, 157.2), (44.9, 179.6), (52.4, 209.6), (78.6, 314.4), (117.9, 471.6)]
F = [78.6 / (1 - a) for a in A]
check("E2 forecasts", all(abs(f - g) < 0.05 for f, g in zip(F, frozen_F)), F=F)
check("E2 bands", all(abs(f / 2 - lo) < 0.06 and abs(2 * f - hi) < 0.06 for f, (lo, hi) in zip(F, frozen_band)),
      bands=[(f / 2, 2 * f) for f in F], note="frozen bands round to 0.1 (179.66 -> 179.6); on the 8-update check grid the INSIDE sets are identical",
      grid_same=all(set(range(0, 480, 8)) & set(t for t in range(0, 480, 8) if f / 2 <= t <= 2 * f) == set(t for t in range(0, 480, 8) if lo <= t <= hi) for f, (lo, hi) in zip(F, frozen_band)))

check("E2 law-exponent variant at a=2/3", abs(78.6 * 3 ** 0.9556 - 224.6) < 0.1, value=78.6 * 3 ** 0.9556)

# E3
lg = lambda p: np.log(p / (1 - p))
check("E3 odds factor", abs(np.exp(0.5) - 1.6487) < 1e-4, factor=np.exp(0.5))
check("E3 10-point drop", abs((lg(0.34) - lg(0.24)) - 0.5) < 0.02, nats_from_034=lg(0.34) - lg(0.24),
      nats_from_0357=lg(0.357) - lg(0.257))

# E4
z, z0, q = sp.symbols("z z0 q", real=True)   # q = reference log-mass of 'not X' (one lumped logit 0)
p = sp.exp(z0 + z) / (sp.exp(z0 + z) + 1)
logpiX = (z0 + z) - sp.log(sp.exp(z0 + z) + 1)
logpiN = -sp.log(sp.exp(z0 + z) + 1)
c1 = sp.simplify(sp.diff(logpiX, z) - (1 - p)) == 0
c2 = sp.simplify(sp.diff(logpiN, z) + p) == 0
p0 = sp.exp(z0) / (sp.exp(z0) + 1)
KL = p * sp.log(p / p0) + (1 - p) * sp.log((1 - p) / (1 - p0))
dKL = sp.diff(KL, z)
c3 = all(abs(float((dKL - p * (1 - p) * z).subs({z0: zz0, z: zz}))) < 1e-12
         for zz0 in (-3.0, -0.6, 0.0, 1.5) for zz in (-4.0, -1.0, -0.2, 0.0, 0.7))
check("E4 tilt calculus", c1 and c2 and c3, dlogpiX=c1, dlogpiN=c2, dKL=c3)

# E5
G, EPS = 8, 1e-6
def h(pp):
    tot = 0.0
    for k in range(1, G):
        w = comb(G, k) * pp**k * (1 - pp) ** (G - k)
        s = np.sqrt(k * (G - k) / (G * (G - 1)))
        tot += w * (k * (k / G - 1) / (s + EPS) * (1 - pp) - (G - k) * (k / G) / (s + EPS) * pp) / G
    return tot
rng = np.random.default_rng(1207)
mc = {}
for pp in (0.02, 0.1, 0.35, 0.7):
    x = rng.random((400_000, G)) < pp
    r = -x.astype(float)
    adv = (r - r.mean(1, keepdims=True)) / (r.std(1, ddof=1, keepdims=True) + EPS)
    val = (adv * (x - pp)).mean(1)
    mc[pp] = (h(pp), val.mean(), val.std() / np.sqrt(len(val)))
check("E5 h(p) closed form = Monte Carlo", all(abs(a_ - b_) < 4 * se + 1e-9 for a_, b_, se in mc.values()),
      table={str(k): v for k, v in mc.items()})

# E6
a, g = sp.symbols("a g", real=True)
watched = sp.Rational(1, 2) * 1 * g          # half the groups, always penalised
unwatched = sp.Rational(1, 2) * a * g        # half the groups, penalised with probability a
contrast0 = sp.Rational(1, 2) * g
c_con = sp.simplify((watched - unwatched) - (1 - a) * contrast0) == 0
c_blind = sp.simplify((watched + unwatched) / 2 - (1 + a) / 2 * contrast0) == 0
check("E6 audit algebra", c_con and c_blind, contrast=str(sp.factor(watched - unwatched)),
      blind=str(sp.factor((watched + unwatched) / 2)))

# E7
BETA = 0.5
sig = lambda u: 1 / (1 + np.exp(-u))
def zstar(p0_, aa):
    if aa == 0:
        return 0.0
    zz0 = lg(p0_)
    f = lambda zz: -aa * h(sig(zz0 + zz)) + BETA * sig(zz0 + zz) * (1 - sig(zz0 + zz)) * zz
    return brentq(f, -60, 0)
grid_a = np.linspace(0, 1, 41)
mono = True
worst = 0.0
for p0_ in np.geomspace(0.004, 0.98, 25):
    zs = np.array([zstar(p0_, aa) for aa in grid_a])
    d = np.diff(zs)
    mono &= bool(np.all(d < 0))
    worst = max(worst, float(d.max())) if worst else float(d.max())
check("E7 z*(a) strictly decreasing in a", mono, max_step=worst, n_prompts=25, n_a=41)

# E8
out = subprocess.run([sys.executable, os.path.join(HERE, "..", "iris", "grpo_fixed_point.py")],
                     capture_output=True, text=True, cwd=os.path.join(HERE, "..", "iris"))
fp = json.load(open(os.path.join(HERE, "..", "iris", "grpo_fixed_point.json")))
pu = {k: np.mean([fp[s][k]["pu"] for s in fp]) for k in ("0.000", "0.125", "0.250", "0.500", "1.000")}
frozen_pu = {"0.000": 0.344, "0.125": 0.278, "0.250": 0.218, "0.500": 0.122, "1.000": 0.020}
pw = [fp[s]["pw_fixed_point"] for s in fp]
check("E8 fixed-point table", out.returncode == 0 and all(abs(pu[k] - frozen_pu[k]) < 0.0015 for k in pu)
      and abs(min(pw) - 0.016) < 0.0015 and abs(max(pw) - 0.021) < 0.0015, pu=pu, pw=pw)

json.dump(res, open(os.path.join(HERE, "eq_check.json"), "w"), indent=1, default=float)
print("ALL PASS" if ok else "SOME FAIL")
sys.exit(0 if ok else 1)
