"""Vera's own scoring of the frozen rule (PREREG 2(3), 2(5), 2(6), 2(6b)) from a table of g values.
Written from the PREREG text only."""
import math
import numpy as np


def n_star(Ns, gs, thr=0.9):
    """Smallest N with g >= thr; g linear in log2 N between the bracketing grid points (first crossing).
    Returns (N*, censored)."""
    Ns = np.asarray(Ns, float)
    gs = np.asarray(gs, float)
    o = np.argsort(Ns)
    Ns, gs = Ns[o], gs[o]
    for i in range(len(Ns)):
        if gs[i] >= thr:
            if i == 0:
                return float(Ns[0]), False
            x0, x1 = math.log2(Ns[i - 1]), math.log2(Ns[i])
            y0, y1 = gs[i - 1], gs[i]
            x = x0 + (thr - y0) * (x1 - x0) / (y1 - y0)
            return float(2 ** x), False
    return float("inf"), True


def ols_slope(ds, ns):
    x = np.log(np.asarray(ds, float))
    y = np.log(np.asarray(ns, float))
    A = np.vstack([x, np.ones_like(x)]).T
    (b, a), *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(b), float(a)


def t_interval_slope(ds, ns, level=0.95):
    from scipy import stats
    x = np.log(np.asarray(ds, float))
    y = np.log(np.asarray(ns, float))
    r = stats.linregress(x, y)
    tq = stats.t.ppf(0.5 + level / 2, len(x) - 2)
    return float(r.slope), (float(r.slope - tq * r.stderr), float(r.slope + tq * r.stderr))


def boot_slope(by_width, draws=2000, seed=0):
    """by_width: {d: [N* of seeds (finite, nonzero)]}; resample seeds within width."""
    rng = np.random.default_rng(seed)
    out = []
    ws = [d for d in by_width if len(by_width[d])]
    for _ in range(draws):
        ds, ns = [], []
        for d in ws:
            v = by_width[d]
            pick = rng.choice(v, size=len(v), replace=True)
            ds += [d] * len(v)
            ns += list(pick)
        if len(set(ds)) >= 2:
            out.append(ols_slope(ds, ns)[0])
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def counting_forecast(d, delta):
    return 2.5 * d * (d - 1) / delta
