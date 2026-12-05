"""Vera's own hit-count and random-placement null (written from the PREREG text, not from Bruno's code).

Rule as I read it (to be re-checked against the frozen PREREG block):
- curve y[0..n-1] on a uniform grid; slope change at index i (1 <= i <= n-2) = |y[i+1] - 2 y[i] + y[i-1]|
- top-3 with non-max suppression: take the largest, drop indices within +-1 of it, repeat; ties -> lower index
- a change point hits if |i - e| <= window for ANY emergence index e
- null: 3 indices drawn uniformly from 1..n-2 with the same pairwise rule (|i-j| >= 2), 10,000 draws;
  p = share of draws with hits >= observed hits (one-sided)
"""
import numpy as np


def second_diff(y):
    y = np.asarray(y, float)
    return np.abs(y[2:] - 2 * y[1:-1] + y[:-2])  # value k belongs to index k+1


def top_k_nms(y, k=3, sep=1):
    d = second_diff(y)
    idx = np.arange(1, len(y) - 1)
    order = sorted(range(len(d)), key=lambda j: (-d[j], idx[j]))
    picked = []
    for j in order:
        i = int(idx[j])
        if all(abs(i - p) > sep for p in picked):
            picked.append(i)
        if len(picked) == k:
            break
    return sorted(picked)


def hits(points, events, window=1):
    return sum(any(abs(p - e) <= window for e in events) for p in points)


def null_placements(n, k=3, sep=1, draws=10000, seed=0):
    rng = np.random.default_rng(seed)
    elig = np.arange(1, n - 1)
    out = []
    while len(out) < draws:
        c = np.sort(rng.choice(elig, size=k, replace=False))
        if np.all(np.diff(c) > sep):
            out.append(c)
    return np.array(out)


def null_p(n, events, observed, k=3, sep=1, window=1, draws=10000, seed=0):
    P = null_placements(n, k, sep, draws, seed)
    h = np.array([hits(c, events, window) for c in P])
    return float(np.mean(h >= observed)), np.bincount(h, minlength=k + 1) / len(h)


def exact_null(n, events, k=3, sep=1, window=1):
    """Exact distribution by enumeration of all valid k-sets (cross-check for the Monte Carlo)."""
    from itertools import combinations
    elig = range(1, n - 1)
    cnt = np.zeros(k + 1)
    for c in combinations(elig, k):
        if all(c[t + 1] - c[t] > sep for t in range(k - 1)):
            cnt[hits(c, events, window)] += 1
    return cnt / cnt.sum()


def coverage(n, events, window=1):
    elig = np.arange(1, n - 1)
    return float(np.mean([any(abs(i - e) <= window for e in events) for i in elig]))
