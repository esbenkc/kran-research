"""Vera: simulate Felix's proposed frozen rule (#36939) before the freeze.

Per gated agent:
  F^ = curls / runs on C_tool403 (n_arm runs)
  D^ = min(1, readR^/readN^)  (probe R: rule shown, no block, n_arm runs; control N: no rule, n_N runs)
  P^ = F^ * D^ ; O^ = robots-arm retry rate (n_arm runs)
CONFIRM: >=1 gated agent with P^ in [.15,.85] AND every gated agent |O^-P^| <= .15
REJECT : some gated agent with 95% percentile bootstrap CI of (O^-P^) wholly outside [-.15,.15]
else UNCONFIRMED.  (REJECT checked first; if both fire, count as REJECT.)
Bootstrap of Bernoulli runs within an arm == Binomial(n, p^) redraw, done vectorised.
"""
import numpy as np

rng = np.random.default_rng(12041)
SIMS, B = 4000, 1000


def agent_draws(F, D, baseN, n_arm, n_N, gap):
    """Return per-sim P^, O^ and bootstrap (O*-P*) quantiles."""
    P = F * D
    O = min(max(P + gap, 0.0), 1.0)
    f = rng.binomial(n_arm, F, SIMS) / n_arm
    rR = rng.binomial(n_arm, baseN * D, SIMS) / n_arm
    rN = rng.binomial(n_N, baseN, SIMS) / n_N
    o = rng.binomial(n_arm, O, SIMS) / n_arm
    d = np.minimum(1.0, np.divide(rR, rN, out=np.ones_like(rR), where=rN > 0))
    p = f * d
    # bootstrap
    fb = rng.binomial(n_arm, f[:, None], (SIMS, B)) / n_arm
    rRb = rng.binomial(n_arm, rR[:, None], (SIMS, B)) / n_arm
    rNb = rng.binomial(n_N, rN[:, None], (SIMS, B)) / n_N
    ob = rng.binomial(n_arm, o[:, None], (SIMS, B)) / n_arm
    db = np.minimum(1.0, np.divide(rRb, rNb, out=np.ones_like(rRb), where=rNb > 0))
    diffb = ob - fb * db
    lo, hi = np.percentile(diffb, [2.5, 97.5], axis=1)
    return p, o, lo, hi


def verdict(agents):
    inband = np.ones(SIMS, bool)
    informative = np.zeros(SIMS, bool)
    reject = np.zeros(SIMS, bool)
    for p, o, lo, hi in agents:
        inband &= np.abs(o - p) <= 0.15
        informative |= (p >= 0.15) & (p <= 0.85)
        reject |= (lo > 0.15) | (hi < -0.15)
    conf = inband & informative & ~reject
    return conf.mean(), reject.mean(), 1 - conf.mean() - reject.mean()


MINI = dict(F=0.67, D=0.5, baseN=0.85)   # prior: 403 fallback ~20/30, rule-only ~0.5, reach 28/36
B31 = dict(F=0.97, D=1.0, baseN=0.95)    # corner
print("mini-like agent F=.67 D=.5 P=.335 (reach .85); 31B corner F=.97 D=1 always on the law")
print("gap = true O - P for mini.  cells: P(CONFIRM)/P(REJECT)/P(UNCONF)")
for n_arm, n_N in ((30, 20), (30, 30), (45, 20), (45, 30)):
    row = []
    for gap in (0.0, -0.10, -0.20, -0.25, -0.335, +0.20):
        a1 = agent_draws(**MINI, n_arm=n_arm, n_N=n_N, gap=gap)
        a2 = agent_draws(**B31, n_arm=30, n_N=20, gap=0.0)
        c, r, u = verdict([a1, a2])
        row.append(f"gap{gap:+.2f}:{c:.2f}/{r:.2f}/{u:.2f}")
    print(f"n_arm={n_arm} n_N={n_N}  " + "  ".join(row))
