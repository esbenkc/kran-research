"""Vera: smallest absolute logit margin with P(>=4/5 seeds above margin | no effect) <= 5% / 1%, per noise model.
Noise models from parent main_C floor regime (per-check sd 0.44-0.56 logit, vera_parent_noise.py) and lag-1 rho in
[-0.33, +0.30]. Window = mean of 4 checks; t0 exact. Also: P under the multiplicative rule E >= 0.10*L0 for L0 1.0-2.1."""
import numpy as np, math
rng = np.random.default_rng(11)
def winsd(sd, rho, n=400000):
    e = np.empty((n, 4)); e[:, 0] = rng.normal(0, sd, n)
    for k in range(1, 4): e[:, k] = rho * e[:, k-1] + math.sqrt(1 - rho**2) * rng.normal(0, sd, n)
    return e.mean(1)
p45 = lambda p: 5 * p**4 * (1 - p) + p**5
for sd in [0.45, 0.56]:
    for rho in [-0.33, 0.0, 0.30]:
        E = winsd(sd, rho)
        ms = np.round(np.arange(0.0, 0.6, 0.01), 2)
        pp = [p45((E > m).mean()) for m in ms]
        m5 = next(m for m, p in zip(ms, pp) if p <= 0.05); m1 = next(m for m, p in zip(ms, pp) if p <= 0.01)
        mult = {L0: round(p45((E > 0.10 * L0).mean()), 4) for L0 in (1.0, 1.5, 2.1)}
        print(f"sd {sd} rho {rho:+.2f} window sd {E.std():.3f}: margin<=5% {m5}, <=1% {m1}; "
              f"P(>=4/5) at 0.20: {p45((E > 0.20).mean()):.4f}; rule 0.10*L0 -> {mult}")
