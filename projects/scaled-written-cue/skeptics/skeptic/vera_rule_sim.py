"""Vera: simulate the WHOLE frozen rule of PREREG.md section 3 (draft at Iris's push) on predicted worlds.
T (continuous) = r_k * P_k * exp(sig * z), then put on the every-8 grid (ceil to a multiple of 8, min 8); a learner
with T > cap-8 (no confirmed T by its cap) is OUT-SLOW. Status: CONFIRMED all sizes >= 2/3 W IN; REJECTED some size
>= 2/3 OUT; outcome parts: sizes, slope (mean per-seed OLS on ln s, in [-1.1056,-0.8056], unsettled if a W learner is
censored), R all 6 IN. No wall-stop censoring modelled (timeline est. ~2 h < 2.5 h)."""
import numpy as np
rng = np.random.default_rng(1129)
P = np.array([40.56, 152.57, 573.88]); s = np.array([2.7345142, 0.6836285, 0.1709071]) / 100
CAP = np.array([96, 320, 1160]); x = np.log(s); xc = x - x.mean()
def grid(T):
    return np.maximum(8, 8 * np.ceil(T / 8))
def draw(r, sig, nseed, n):
    T = np.asarray(r)[None, None, :] * P * np.exp(sig * rng.standard_normal((n, nseed, 3)))
    Tg = grid(T); cens = Tg > CAP - 8
    return np.where(cens, np.inf, Tg), cens
def run(rW, rR, sig, n=40000):
    W, cW = draw(rW, sig, 3, n); R, cR = draw(rR, sig, 2, n)
    inW = (W >= 0.5 * P) & (W <= 2 * P); inR = (R >= 0.5 * P) & (R <= 2 * P)
    conf = (inW.sum(1) >= 2).all(1); rej = ((~inW).sum(1) >= 2).any(1)
    lt = np.log(np.where(cW, 1.0, W)); sl = (lt * xc).sum(2) / (xc ** 2).sum()
    sl_ok = np.abs(sl.mean(1) + 0.9556) <= 0.15; sl_uns = cW.any((1, 2))
    p3 = inR.all((1, 2))
    held = conf & sl_ok & ~sl_uns & p3
    failed = ~conf | (~sl_ok & ~sl_uns) | ~p3
    return conf.mean(), rej.mean(), held.mean(), failed.mean(), p3.mean()
print('sig  scenario                         P(CONF) P(REJ) P(held) P(failed) P(R all IN)')
SC = [('law everywhere', [1, 1, 1], [1, 1, 1]), ('W 1.5x', [1.5] * 3, [1] * 3), ('W 2x', [2] * 3, [1] * 3), ('W 3x', [3] * 3, [1] * 3),
      ('W 0.5x', [.5] * 3, [1] * 3), ('W ceiling k1, 2.5x k3/k5', [0.93, 2.5, 2.5], [1] * 3), ('W slope -0.75 (k1 at law)', [1, 4 ** .2056 / 4 ** 0, 16 ** .2056], [1] * 3),
      ('W law, R 1.5x (location)', [1] * 3, [1.5] * 3), ('W law, R 2.5x', [1] * 3, [2.5] * 3), ('W 1.15x like planted k5', [1, 1, 1.15], [1, 1, 1.15])]
for sig in (0.12, 0.17, 0.25):
    for name, rW, rR in SC:
        r = run(rW, rR, sig)
        print('%.2f %-32s %.3f   %.3f  %.3f   %.3f     %.3f' % ((sig, name) + r))
