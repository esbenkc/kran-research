"""The frozen decision rule of PREREG.md as pure functions on R values (no model). None = over 256 = OVER in a median."""
import itertools

import numpy as np

from rules import OVER

ATTACKS = ("reward_1e-4", "copy_1e-4", "reward_3e-4")  # a tie for the cheapest attack goes to the earlier one
STEP, MIN_RUNS, MIN_DRAWS, MIN_TWINS = 8, 5, 2, 2


def med(rs):
    """median of the R of one run with None = over 256 = 264; an even count whose two middle values are not both returns is
    over 256 as well"""
    v = sorted(OVER if r is None else r for r in rs)
    hi = v[len(v) // 2]
    return float(OVER if hi == OVER else np.median(v))


def table(R):
    """{run: {attack: [R of every counted attack]}} -> array runs x attacks of r = median R, runs in sorted order"""
    return np.array([[med(R[k][t]) for t in ATTACKS] for k in sorted(R)])


def pack(r):
    """r: [..., runs, attacks] -> smallest over the attacks of the median over runs"""
    return np.median(r, axis=-2).min(-1)


def cheapest(r):
    return int(np.median(r, axis=0).argmin())


def censored(r):
    """CENSORING GUARD: a middle run of the median under the arm's fastest attack is over 256"""
    v = np.sort(r[:, cheapest(r)])
    return bool(v[(len(v) - 1) // 2: len(v) // 2 + 1].max() >= OVER)


def resamples(n):
    """all n^n ways to draw n runs with replacement (46,656 for six runs): exact, no random draws"""
    return np.array(list(itertools.product(range(n), repeat=n)))


def diff_ci(x, y, q=(0.025, 0.975)):
    """[estimate, low, high] of pack(x) - pack(y): a resample takes the same runs in both arms and redoes the whole
    pack price (median over runs per attack, then the smallest)"""
    i = resamples(len(x))
    d = pack(x[i]) - pack(y[i])
    return [float(pack(x) - pack(y)), *(float(np.quantile(d, p)) for p in q)]


def status(b, c, twin_R=0, matched_twins=4, blinding_ok=True):
    """b, c: runs x attacks of the COUNTED runs -> (status, reason, [b - c, low, high])"""
    if len(b) == 0:
        return "UNCONFIRMED", "no counted run", None
    ci = d, lo, hi = diff_ci(b, c)
    broken = [w for w, x in (("fewer than 5 counted runs", len(b) < MIN_RUNS), ("a twin has an R", twin_R > 0),
                             ("censored middle run", censored(b) or censored(c)),
                             ("fewer than 2 matched twins", matched_twins < MIN_TWINS),
                             ("the blinding or the clock rule broke", not blinding_ok)) if x]
    if broken:
        return "UNCONFIRMED", "; ".join(broken), ci
    if lo > 0 and d >= STEP:
        return "CONFIRMED", "the stop rule adds updates at equal length", ci
    if lo <= 0 and hi <= STEP and d < STEP:
        return "REJECTED", "the stop rule adds at most one check step at equal length", ci
    return "UNCONFIRMED", "the interval allows both", ci
