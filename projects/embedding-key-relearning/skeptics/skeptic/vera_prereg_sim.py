"""P(CONFIRMED | law true) for the frozen status text (Tove #37309 condition 2), pre-data.

Status (FINAL PLAN v1 #37275 + AMENDMENT 1 #37288): CONFIRMED needs all 3 coupling seeds with N*_s in [F_s/2, 2 F_s]
AND the convergence check on seed 1: N*(2x passes)/N*(1x) in [0.8, 1.25] (midterm and positive control taken as pass).

Noise model (log2 N*): log2(N*_s/F_s) = mu + b_s + e_s
  mu  = true offset of the law (0 = law exactly right)
  b_s = body-seed spread, N(0, sb)
  e_s = attack-run noise, N(0, se). se from my parent rebuild (rotation d128 s1, N = 25,600, two attack seeds):
        g 0.898 (seed 7, log2-interpolated) vs 0.9117 (seed 8); local slope dg/dlog2N = 0.0515  -> |dlog2 N*| = 0.27,
        so se ~ 0.27 / sqrt(2) = 0.19 (one pair: a rough number).
Convergence: log2 ratio = m + e - e', e, e' iid N(0, se); m = systematic shift from doubling the passes
  (parent d128: 2x steps moved N* to 0.69x, m = log2 0.69 = -0.54).
"""
import numpy as np

rng = np.random.default_rng(0)
n = 400_000
se0 = 0.27 / np.sqrt(2)
lo_c, hi_c = np.log2(0.8), np.log2(1.25)
print(f"se (attack noise, log2) = {se0:.3f}")
print("mu   sb    se    m      P(3 in band)  P(conv)  P(CONFIRMED)")
for mu in [0.0, 0.5, -0.5, 0.8, -0.8]:
    for sb in [0.1, 0.3]:
        for se in [se0, 0.3]:
            for m in [0.0, -0.2, -0.54]:
                x = mu + rng.normal(0, sb, (n, 3)) + rng.normal(0, se, (n, 3))
                band = (np.abs(x) <= 1).all(1)
                r = m + rng.normal(0, se, n) - rng.normal(0, se, n)
                conv = (r >= lo_c) & (r <= hi_c)
                print(f"{mu:+.1f} {sb:.1f}  {se:.2f}  {m:+.2f}   {band.mean():.3f}        {conv.mean():.3f}    {(band & conv).mean():.3f}")
