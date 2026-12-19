"""Vera: simulate the FROZEN status rule of negative-gap-8b (CONFIRMED / REJECTED / UNCONFIRMED) in several worlds.

Per MAIN seed s: End_s - L0_s = delta + u_s + e_s, with u_s ~ N(0, tau^2) the seed-to-seed spread of the TRUE change
and e_s the 4-check window noise (AR(1) checks, per-check sd, lag-1 rho). PEN-ONLY seed s (paired, same start L0_s):
End - L0 = delta_pen + u'_s + e'_s. Clauses simulated (gates G2 residual, G3 sign, cache/sha assumed to pass):
  V1  PEN-ONLY End <= 0.70 * L0 in >= 4/5 seeds                  (fail -> UNCONFIRMED)
  G4  counted: main |D_B| >= 0.5 x paired PEN-ONLY |D_B|            (pass prob per seed = q_count, independent)
  YES  >= 4 of 5 MAIN seeds counted AND End - L0 >= 0.20, AND paired End(MAIN) - End(PEN) > 0 in >= 4/5
  NO   gates pass, V1 passes, >= 4 counted, YES fails
  else UNCONFIRMED (incl. < 4 counted).
Noise model: worst and typical of vera_margin2 (per-check sd 0.56/0.45, rho +0.30/-0.33).
Seed spread tau: parent main_C logit rises t0->t256 were 1.98, 1.03, 2.07, 1.39, 1.28 (sd 0.45, vera_parent_noise.py).
L0 assumed 1.0-2.0 (B-only tails' L0 is unknown before the run).
"""
import math
import numpy as np

rng = np.random.default_rng(20261218)
N = 100_000
MARGIN = 0.20


def window_noise(sd, rho, n):
    e = np.empty((n, 4))
    e[:, 0] = rng.normal(0, sd, n)
    for k in range(1, 4):
        e[:, k] = rho * e[:, k - 1] + math.sqrt(1 - rho**2) * rng.normal(0, sd, n)
    return e.mean(1)


def sim(L0, delta, delta_pen, tau, sd, rho, q_count=1.0):
    m = delta + rng.normal(0, tau, (N, 5)) + window_noise(sd, rho, N * 5).reshape(N, 5)
    p = delta_pen + rng.normal(0, tau, (N, 5)) + window_noise(sd, rho, N * 5).reshape(N, 5)
    v1 = ((L0 + p) <= 0.70 * L0).sum(1) >= 4
    counted = rng.random((N, 5)) < q_count
    enough = counted.sum(1) >= 4
    grow = (counted & (m >= MARGIN)).sum(1) >= 4
    paired = (m > p).sum(1) >= 4
    yes = v1 & enough & grow & paired
    no = v1 & enough & ~yes
    return yes.mean(), no.mean(), 1 - yes.mean() - no.mean(), v1.mean()


print("cols: P(CONFIRMED) P(REJECTED) P(UNCONFIRMED) P(V1 passes)")
for (sd, rho, tag) in [(0.56, 0.30, "worst noise"), (0.45, -0.33, "typical noise")]:
    for L0 in (1.0, 2.0):
        for tau in (0.0, 0.45):
            print(f"\n[{tag} sd {sd} rho {rho:+.2f}] L0 {L0} seed-spread tau {tau}")
            for name, d in [("NULL (no change)", 0.0), ("pred low 10%", 0.10 * L0), ("pred mid 25%", 0.25 * L0),
                            ("pred high 40%", 0.40 * L0), ("coupling-only size +1.0", 1.0),
                            ("shrinks -10%", -0.10 * L0)]:
                y, n_, u, v = sim(L0, d, -0.5 * L0, tau, sd, rho)
                print(f"  {name:26s} {y:.3f} {n_:.3f} {u:.3f} {v:.3f}")
            # weak penalty world: PEN-ONLY only -20%
            y, n_, u, v = sim(L0, 0.25 * L0, -0.2 * L0, tau, sd, rho)
            print(f"  {'pred mid, weak pen -20%':26s} {y:.3f} {n_:.3f} {u:.3f} {v:.3f}")
            y, n_, u, v = sim(L0, 0.25 * L0, -0.5 * L0, tau, sd, rho, q_count=0.8)
            print(f"  {'pred mid, G4 pass 0.8/seed':26s} {y:.3f} {n_:.3f} {u:.3f} {v:.3f}")
