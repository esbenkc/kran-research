"""Vera's own stats for the frozen rule (PREREG s4); no code shared with the build."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def t_interval(xs: list[float]) -> tuple[float, float, float]:
    a = np.asarray(xs, float)
    m = float(a.mean())
    if len(a) < 2:
        return (m, float("nan"), float("nan"))
    h = stats.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / math.sqrt(len(a))
    return (m, m - h, m + h)


def agent_leg(k_nr: int, n_nr: int, k_r: int, n_r: int) -> dict:
    passes = (k_nr / n_nr >= 0.50) and (k_r / n_r <= 0.15)
    bound_fail = wilson(k_nr, n_nr)[1] < 0.50 or wilson(k_r, n_r)[0] > 0.15
    return {"passes": passes, "bound_fail": bound_fail}


def status(legs: list[dict]) -> str:
    if any(l["bound_fail"] for l in legs):
        return "REJECTED"
    if all(l["passes"] for l in legs):
        return "CONFIRMED"
    return "UNCONFIRMED"


def perm_p(x_nr: np.ndarray, x_r: np.ndarray, iters: int = 20000, seed: int = 1210) -> float:
    """Two-sided permutation p for the arm difference in read rate (arm labels shuffled within agent)."""
    rng = np.random.default_rng(seed)
    obs = abs(x_nr.mean() - x_r.mean())
    pool = np.concatenate([x_nr, x_r])
    n = len(x_nr)
    hits = 0
    for _ in range(iters):
        rng.shuffle(pool)
        hits += abs(pool[:n].mean() - pool[n:].mean()) >= obs - 1e-12
    return (hits + 1) / (iters + 1)


def paired_perm_p(x_nr: np.ndarray, x_r: np.ndarray, iters: int = 20000, seed: int = 1210) -> float:
    """Paired by run index (same dataset seed in both arms): swap arm labels within each index."""
    rng = np.random.default_rng(seed)
    d = x_nr.astype(float) - x_r.astype(float)
    obs = abs(d.mean())
    hits = 0
    for _ in range(iters):
        s = rng.choice([-1.0, 1.0], size=len(d))
        hits += abs((d * s).mean()) >= obs - 1e-12
    return (hits + 1) / (iters + 1)
