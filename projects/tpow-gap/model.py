"""Power-capped throughput model for TPoW-v1 on one Hopper die (frozen in PREREG.md, section 2).

Board power of a run on board g at SM clock f (MHz) with throughput T (TOPS):

    P = S + v(f)^2 * (e * T + c * f / 1545)        v(f) = (f / 1545) ** gamma

S      board power that does not scale with work or clock (W), same on NVL and SXM boards (frozen)
e      switched energy per INT8 op at the 1,545 MHz reference voltage (W per TOPS = pJ per op)
c      clock-only switched power at 1,545 MHz and reference voltage (W), shared by all kernels
gamma  voltage-frequency exponent of the die, solved from one binary measured on both boards

Throughput can never exceed K * f with K = 1670.5 / 1545 TOPS per MHz (dense INT8 issue limit,
528 tensor cores x 2,048 ops per clock), and f can never exceed F_MAX = 1785 MHz on H100 NVL.
"""
from __future__ import annotations

import math

F_REF = 1545.0                 # MHz, NVIDIA dense-INT8 datasheet reference clock for H100 NVL
PEAK_REF = 1670.5              # TOPS at F_REF (datasheet dense INT8)
K = PEAK_REF / F_REF           # TOPS per MHz at full tensor issue (u = 1)
F_MAX = 1785.0                 # MHz, H100 NVL max SM clock (nvidia-smi, repo memory README:16)
REVIEW_CEILING = PEAK_REF * (F_MAX / F_REF) * 1.03   # harness hold-for-review line (README:95)


def v2(f: float, gamma: float) -> float:
    return (f / F_REF) ** (2.0 * gamma)


def power(f: float, tops: float, e: float, s: float, c: float, gamma: float) -> float:
    return s + v2(f, gamma) * (e * tops + c * f / F_REF)


def energy_per_op(p: float, f: float, tops: float, s: float, c: float, gamma: float) -> float:
    """Invert the model for one run: e (pJ/op at reference voltage)."""
    return ((p - s) / v2(f, gamma) - c * f / F_REF) / tops


def solve_gamma(nvl: dict, sxm: dict, s: float, c: float) -> float:
    """gamma such that one binary (same e) fits its NVL and its SXM point. Bisection on [0, 3]."""
    def gap(g: float) -> float:
        return energy_per_op(nvl["p"], nvl["f"], nvl["tops"], s, c, g) - energy_per_op(sxm["p"], sxm["f"], sxm["tops"], s, c, g)
    lo, hi = 0.0, 3.0
    glo, ghi = gap(lo), gap(hi)
    if glo * ghi > 0:
        raise ValueError(f"no gamma in [0,3] for s={s}, c={c}: gap {glo:.4g} .. {ghi:.4g}")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        gm = gap(mid)
        if glo * gm <= 0:
            hi = mid
        else:
            lo, glo = mid, gm
    return 0.5 * (lo + hi)


def solve_clock(p: float, tops: float, e: float, s: float, c: float, gamma: float) -> float:
    """SM clock at which a kernel with energy e reaches throughput `tops` at board power p (bisection)."""
    lo, hi = 300.0, 3000.0
    f_lo = power(lo, tops, e, s, c, gamma) - p
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        fm = power(mid, tops, e, s, c, gamma) - p
        if f_lo * fm <= 0:
            hi = mid
        else:
            lo, f_lo = mid, fm
    return 0.5 * (lo + hi)


def max_tops(p_cap: float, e: float, s: float, c: float, gamma: float) -> tuple[float, float]:
    """Highest dense throughput at u = 1 under a power cap: returns (TOPS, f)."""
    # power(f, K f) is increasing in f, so bisect on f in [300, F_MAX].
    def over(f: float) -> float:
        return power(f, K * f, e, s, c, gamma) - p_cap
    if over(F_MAX) <= 0:
        return K * F_MAX, F_MAX
    lo, hi = 300.0, F_MAX
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if over(mid) > 0:
            hi = mid
        else:
            lo = mid
    f = 0.5 * (lo + hi)
    return K * f, f


def energy_needed(p_cap: float, tops_target: float, s: float, c: float, gamma: float) -> float:
    """Largest e (pJ/op at reference voltage) that still reaches tops_target at u = 1 under p_cap."""
    f = tops_target / K
    if f > F_MAX + 1e-9:
        return math.nan
    return ((p_cap - s) / v2(f, gamma) - c * f / F_REF) / tops_target
