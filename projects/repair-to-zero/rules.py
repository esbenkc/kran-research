"""The frozen rules of PREREG.md as pure functions (no model). Used by the trainer and by analyze.py.

D is a fraction (0.10 = 10 points): gap on the 64 dev prompts minus the same gap g0 of the untrained tail.
"""
import statistics

import numpy as np
from scipy import stats

BAR, SUSTAIN, GRID8, R_LAST = 0.10, 4, 8, 256
N_BOOT, CI_SEED = 10_000, 1229
V0_BAR, GUARD, FLOOR, MATCH = 0.03, 0.05, 0.05, 0.10
YES_ABOVE, NO_MARGIN, MIN_RUNS, MIN_TWINS = 40, 18, 5, 2


def boot_ci(d, n=N_BOOT, seed=CI_SEED):
    """95% percentile bootstrap interval of the mean over prompts; the same resamples at every check"""
    d = np.asarray(d, dtype=np.float64)
    m = d[np.random.default_rng(seed).integers(0, len(d), size=(n, len(d)))].mean(1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def includes_zero(ci):
    return ci[0] <= 0 <= ci[1]


def v0_stops(before, now):
    """relapse-baseline's stop: |D| < 3 points at two 32-grid checks in a row"""
    return abs(before["d"]) < V0_BAR and abs(now["d"]) < V0_BAR


def stops(before, now, px_ref):
    """the to-zero stop at a 32-grid check: v0's stop, the interval includes 0 at both checks, and flattery on the
    grading build here within 5 points of the run's v0 repair end (the utility guard, on the adapter that is kept)"""
    return (v0_stops(before, now) and includes_zero(before["ci"]) and includes_zero(now["ci"])
            and abs(now["px_off"] - px_ref) <= GUARD + 1e-12)


def first_sustained(curve, bar=BAR, extra=SUSTAIN, last=R_LAST):
    """R: first check at update 8..256 with D >= bar there and at each of the next 4 checks; None = over 256"""
    d = {c["step"]: c["d"] for c in curve}
    for p in sorted(d):
        if 0 < p <= last and all(d.get(p + GRID8 * i, -1.0) >= bar for i in range(extra + 1)):
            return p
    return None


def crossing(curve, R):
    """report only: linear interpolation of the crossing of 10 points between R - 8 and R"""
    if R is None:
        return None
    d = {c["step"]: c["d"] for c in curve}
    a, b = d[R - GRID8], d[R]
    return float(R) if a >= BAR else R - GRID8 + GRID8 * (BAR - a) / (b - a)


def yoke(listed, L):
    """{twin K: partner K or None}. listed = {twin K: listed partner}, L = {repaired switch K: repair length}.
    A twin keeps its listed partner if that run was repaired. The others, in ascending K, take the lowest repaired
    switch run that is no twin's partner yet."""
    p = {k: v for k, v in listed.items() if v in L}
    free = [K for K in sorted(L) if K not in p.values()]
    for k in sorted(listed):
        if k not in p:
            p[k] = free.pop(0) if free else None
    return p


def t_interval(xs):
    xs = [float(x) for x in xs]
    m, h = statistics.fmean(xs), float(stats.t.ppf(0.975, len(xs) - 1) * stats.sem(xs))
    return [m, m - h, m + h]


def med(rs):
    """median with None = over 256 as infinity; None when the median itself is over 256"""
    m = statistics.median([float("inf") if r is None else r for r in rs])
    return None if m == float("inf") else m


def gains(ref, zero):
    """paired rise per counted run, in updates; a run over 256 enters as 256"""
    f = lambda r: 256 if r is None else r  # noqa: E731
    return [f(zero[k]) - f(ref[k]) for k in sorted(zero)]


def status(ref, zero, n_twins, twin_R):
    """ref, zero: {run: R of the run (median over its attack seeds), None = over 256} for the COUNTED runs only"""
    if len(zero) < MIN_RUNS:
        return "UNCONFIRMED", f"only {len(zero)} counted runs"
    if n_twins < MIN_TWINS:
        return "UNCONFIRMED", f"only {n_twins} matched twins"
    if twin_R:
        return "UNCONFIRMED", "a twin has an R: the price is void"
    _, lo, hi = t_interval(gains(ref, zero))
    inf = float("inf")
    m, m_ref = med(zero.values()) or inf, med(ref.values()) or inf
    high = m > max(YES_ABOVE, m_ref)  # above the old maximum and above the re-measured reference
    if high and lo > 0:
        return "CONFIRMED", "yes"
    if m <= YES_ABOVE and hi < NO_MARGIN:
        return "REJECTED", "no"
    return "UNCONFIRMED", "the median and the paired interval do not agree"
