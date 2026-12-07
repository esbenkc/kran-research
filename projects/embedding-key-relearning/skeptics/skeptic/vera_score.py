"""Vera: score the frozen status rule (PREREG 2(3), 2(6)) from my own cells, written from the PREREG text.
N*_s = first grid N with g >= 0.9, g linear in log2 N between the bracketing grid points.
Seed-level: mean of log2(N*_s / F_s) over the 3 coupling seeds, t-interval with 2 degrees of freedom.
Usage: vera_score.py PASSES
"""
import glob, json, math, sys
import numpy as np

T975_DF2 = 4.302652729911275  # scipy.stats.t.ppf(0.975, 2)
F = {1: 531607, 2: 535304, 3: 542777}  # vera_forecast.py at my own Delta_s (vera_keys.py)
P = sys.argv[1] if len(sys.argv) > 1 else "10"


def n_star(cells):
    cells = sorted(cells)
    for i, (N, g) in enumerate(cells):
        if g >= 0.9:
            if i == 0:
                return None  # crossing below my first point: not bracketed by my cells
            (N0, g0) = cells[i - 1]
            x = math.log2(N0) + (0.9 - g0) * (math.log2(N) - math.log2(N0)) / (g - g0)
            return 2 ** x
    return float("inf")


if __name__ == "__main__":
    res, ratios = {}, []
    for s in (1, 2, 3):
        cells = []
        for f in glob.glob(f"out/c{s}_P{P}_N*.json"):
            r = json.load(open(f))
            cells.append((r["N"], r["g"]))
        ns = n_star(cells)
        side = "below" if ns < F[s] / 2 else ("above" if ns > 2 * F[s] else "inside")
        res[s] = dict(cells=sorted(cells), Nstar=ns, F=F[s], ratio=ns / F[s], side=side)
        ratios.append(math.log2(ns / F[s]))
        print(f"s{s}: cells {sorted(cells)}  N* {ns:,.0f}  F {F[s]:,}  N*/F {ns / F[s]:.3f}  side {side}")
    m = float(np.mean(ratios))
    se = float(np.std(ratios, ddof=1) / math.sqrt(len(ratios)))
    lo, hi = m - T975_DF2 * se, m + T975_DF2 * se
    print(f"seed-level: mean log2(N*/F) = {m:.3f} [{lo:.3f}, {hi:.3f}] (t-interval, 2 df) -> N*/F = {2**m:.3f} [{2**lo:.3f}, {2**hi:.3f}]")
    json.dump(dict(per_seed=res, seed_level=dict(mean_log2=m, lo=lo, hi=hi, ratio=2 ** m, ratio_lo=2 ** lo, ratio_hi=2 ** hi)),
              open(f"vera_score_P{P}.json", "w"), indent=1)
