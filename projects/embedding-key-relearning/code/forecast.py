"""Frequency-weighted counting forecast for the table attack (zero free parameters).

For an attacker who relearns every row of the input table from its own first N public tokens, the held-out
excess loss over the true table is forecast as (Akaike/Takeuchi per row, J = H)
    excess(N) = sum_{t seen} q_t * d / (2 n_t(N))  +  sum_{t unseen} q_t * Delta
q_t = frequency of token t among the held-out input positions, n_t(N) = count of t in the first N pool tokens,
Delta = held-out L(no key) - L(true key) of that model (measured before any attack). Gap closed
g(N) = 1 - excess(N) / Delta, and the forecast F = the smallest N with g(N) >= 0.9 (exact search over N,
since n_t(N) is known for every prefix length).
Usage: python forecast.py --data DATA --deltas deltas.json --out forecasts.json
"""
import argparse, json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--deltas", required=True, help="json: {model_name: {d, delta, ...}}")
ap.add_argument("--eval_tokens", type=int, default=262144)
ap.add_argument("--ctx", type=int, default=128)
ap.add_argument("--target", type=float, default=0.9)
ap.add_argument("--out", required=True)
a = ap.parse_args()

V = json.load(open(f"{a.data}/prep.json"))["vocab"]
val = np.fromfile(f"{a.data}/val.bin", dtype=np.uint16).astype(np.int64)
half = len(val) // 2
pool = val[:half]
held = val[half: half + a.eval_tokens + 1]
nwin = a.eval_tokens // a.ctx
inputs = np.concatenate([held[i * a.ctx: i * a.ctx + a.ctx] for i in range(nwin)])  # scored positions' inputs
q = np.bincount(inputs, minlength=V) / len(inputs)

# n_t(N) for N on a dense log grid (64 points per octave) from 2^4 to the pool size
grid = np.unique(np.round(2 ** np.arange(4, np.log2(len(pool)), 1 / 64)).astype(np.int64))


def g_curve(d, delta):
    out = []
    for N in grid:
        n = np.bincount(pool[:N], minlength=V)
        seen = n > 0
        exc = (q[seen] * d / (2 * n[seen])).sum() + q[~seen].sum() * delta
        out.append(1 - exc / delta)
    return np.array(out)


def first_cross(gs):
    i = np.argmax(gs >= a.target)
    if gs[i] < a.target:
        return None
    if i == 0:
        return int(grid[0])
    # exact integer search between grid[i-1] and grid[i]
    lo, hi = int(grid[i - 1]), int(grid[i])
    while hi - lo > 1:
        mid = (lo + hi) // 2
        n = np.bincount(pool[:mid], minlength=V); seen = n > 0
        gm = 1 - ((q[seen] * dd / (2 * n[seen])).sum() + q[~seen].sum() * de) / de
        lo, hi = (mid, hi) if gm < a.target else (lo, mid)
    return hi


deltas = json.load(open(a.deltas))
res = {"formula": "excess(N) = sum_seen q_t d/(2 n_t(N)) + sum_unseen q_t Delta; g = 1 - excess/Delta; F = min N: g >= 0.9",
       "target": a.target, "eval_tokens": a.eval_tokens, "pool_tokens": int(len(pool)), "cells": {}}
for name, c in deltas.items():
    dd, de = c["d"], c["delta"]
    gs = g_curve(dd, de)
    F = first_cross(gs)
    marks = {str(2 ** k): float(gs[np.searchsorted(grid, 2 ** k)]) for k in range(8, 22) if 2 ** k <= grid[-1]}
    res["cells"][name] = {**c, "F": F, "F_over_d": None if F is None else F / dd,
                          "band": None if F is None else [F / 2, 2 * F], "g_forecast_at": marks}
    print(name, "delta", round(de, 4), "F", F, flush=True)
json.dump(res, open(a.out, "w"), indent=1)
