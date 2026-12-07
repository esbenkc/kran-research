# Vera: simulate candidate FROZEN status rules (Tove #38225) before the prereg push.
# Per cue c (3 cues) and seed s (3 seeds): rho0_cs (forecast), f_cs measured.
# Agreement band in f units: [min(r/2, r-0.10), max(2r, r+0.10)]  (within 2x OR |f-r|<=0.10)
import numpy as np
from scipy import stats
rng = np.random.default_rng(7)
N = 20000
T2 = stats.t.ppf(0.975, 2)  # 4.303
def band(r): return np.minimum(r/2, r-0.10), np.maximum(2*r, r+0.10)
def rule_seed(f, r):
    # f, r: (N, 3 cues, 3 seeds). Seed-level t-interval on mean f per cue vs band of mean rho0.
    m = f.mean(2); se = f.std(2, ddof=1)/np.sqrt(3)
    lo, hi = m - T2*se, m + T2*se
    blo, bhi = band(r.mean(2))
    inside = (lo >= blo) & (hi <= bhi)
    outside = (hi < blo) | (lo > bhi)
    yes = inside.all(1); no = outside.any(1)
    return yes, no & ~yes, ~yes & ~no
def rule_seed_mean(f, r):
    # point rule on seed mean: mean f in band for every cue -> YES; else NO (no unsettled)
    blo, bhi = band(r.mean(2)); m = f.mean(2)
    yes = ((m >= blo) & (m <= bhi)).all(1)
    return yes, ~yes, np.zeros_like(yes)
def rule_cells(f, r, k=8):
    blo, bhi = band(r); ok = (f >= blo) & (f <= bhi)
    yes = ok.reshape(N, -1).sum(1) >= k
    return yes, ~yes, np.zeros_like(yes)
worlds = {
  "YES remove-all rho.95 f=rho":      ([.95,.95,.95], [.95,.95,.95]),
  "YES graded rho.9/.5/.15 f=rho":    ([.9,.5,.15],   [.9,.5,.15]),
  "NO  k0 hides f=.10 (rho.95)":      ([.95,.95,.95], [.10,.60,.90]),
  "NO  k0 partial f=.35 (rho.95)":    ([.95,.95,.95], [.35,.80,.95]),
  "edge f=rho/2.2 at k0 (rho.95)":    ([.95,.95,.95], [.43,.95,.95]),
}
for sd in [0.08, 0.15, 0.25]:
    print(f"--- seed SD of f = {sd}; rho0 seed SD 0.03 ---")
    for name,(r,ft) in worlds.items():
        r = np.array(r)[None,:,None] + rng.normal(0,0.03,(N,3,3))
        f = np.array(ft)[None,:,None] + rng.normal(0,sd,(N,3,3))
        out = []
        for rn, rule in [("seedT", rule_seed), ("seedMean", rule_seed_mean), ("cells>=8", rule_cells)]:
            y,n,u = rule(f, r)
            out.append(f"{rn}: Y{y.mean():.2f}/N{n.mean():.2f}/U{u.mean():.2f}")
        print(f"{name:34s} " + "  ".join(out))

print("\n=== variants with an unsettled zone ===")
def rule_cells3(f, r):
    blo, bhi = band(r); k = ((f >= blo) & (f <= bhi)).reshape(N,-1).sum(1)
    return k >= 8, k <= 6, k == 7
def rule_mean_margin(f, r, m_=0.05):
    blo, bhi = band(r.mean(2)); m = f.mean(2)
    inside = (m >= blo) & (m <= bhi)
    far = (m < blo - m_) | (m > bhi + m_)
    yes = inside.all(1); no = far.any(1) & ~yes
    return yes, no, ~yes & ~no
for sd in [0.08, 0.15, 0.25]:
    print(f"--- seed SD of f = {sd} ---")
    for name,(r,ft) in worlds.items():
        r = np.array(r)[None,:,None] + rng.normal(0,0.03,(N,3,3))
        f = np.array(ft)[None,:,None] + rng.normal(0,sd,(N,3,3))
        out = []
        for rn, rule in [("cells 8/7/6", rule_cells3), ("mean+.05 margin", rule_mean_margin)]:
            y,n,u = rule(f, r); out.append(f"{rn}: Y{y.mean():.2f}/N{n.mean():.2f}/U{u.mean():.2f}")
        print(f"{name:34s} " + "  ".join(out))
