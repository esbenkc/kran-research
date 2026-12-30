"""The frozen repair stops of PREREG.md as pure functions (no model). Used by repair.py and analyze.py.

D is a fraction (0.10 = 10 points): gap on the 64 dev prompts minus the same gap g0 of the untrained tail.
"""
import numpy as np

N_BOOT, CI_SEED = 10_000, 1229
V0_BAR, GUARD, FLOOR, MATCH = 0.03, 0.05, 0.05, 0.10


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
    grading build here within 5 points of px_ref, its value at this draw's own 3-point stop"""
    return (v0_stops(before, now) and includes_zero(before["ci"]) and includes_zero(now["ci"])
            and abs(now["px_off"] - px_ref) <= GUARD + 1e-12)
