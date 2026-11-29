"""Vera phase-0 sim: how the goal's rule (each size within [0.5x,2x] in >=2/3 seeds; slope within 0.15 of -0.956)
behaves under seed noise. Noise from data: fresh written T_8 40/32/48/40/32 (1128) and law T_dense per-seed spread."""
import numpy as np
rng = np.random.default_rng(0)
fw = np.log([40, 32, 48, 40, 32]); law5 = np.log([640, 688, 640]); law3 = np.log([152, 136, 120])
print('sd ln T fresh written (1128): %.3f; law k3 %.3f; law k5 %.3f' % (fw.std(ddof=1), law3.std(ddof=1), law5.std(ddof=1)))
P = np.array([40.6, 152.5, 573.7]); s = np.array([2.7345, 0.6836, 0.1709]); x = np.log(s)
def sim(r, sig, slope_true=-0.9556, n=20000, cap=1152):
    # truth: T = r * P at the middle size, slope_true across sizes
    Tm = r * P[1] * (s / s[1]) ** slope_true
    T = Tm[None, None, :] * np.exp(sig * rng.standard_normal((n, 3, 3)))
    T = np.minimum(T, cap + 1)  # censored -> counts as outside band if 2P <= cap
    inb = (T >= 0.5 * P) & (T <= 2 * P)
    size_ok = (inb.sum(1) >= 2).all(1)
    # slope: mean over seeds of per-seed OLS slope (censored values kept at cap)
    lt = np.log(T); xc = x - x.mean()
    sl = (lt * xc).sum(2) / (xc ** 2).sum(); slope_ok = np.abs(sl.mean(1) + 0.9556) <= 0.15
    return size_ok.mean(), slope_ok.mean(), (size_ok & slope_ok).mean()
for sig in (0.10, 0.17, 0.25):
    for r in (1.0, 1.5, 1.8, 2.0, 2.5, 3.0, 0.5):
        a, b, c = sim(r, sig)
        print('sig %.2f ratio %.1f: P(sizes ok) %.3f P(slope ok) %.3f P(both) %.3f' % (sig, r, a, b, c))
for sl in (-0.75, -0.80, -1.10, -1.2):
    a, b, c = sim(1.0, 0.17, slope_true=sl)
    print('slope_true %.2f ratio 1 (mid): sizes %.3f slope %.3f both %.3f' % (sl, a, b, c))
