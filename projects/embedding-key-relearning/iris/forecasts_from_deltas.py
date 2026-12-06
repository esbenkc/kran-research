"""Wrapper: per-seed frozen forecast F_s (PREREG 2(4), capped form) from a deltas file.

Uses the definitions of iris/table_forecast.py (the frozen code) without changing them: it executes that file's
function block (everything before its command-line section) and calls g_F and F.

Usage: VAL_BIN=<parent val.bin> python iris/forecasts_from_deltas.py DELTAS.json OUT.json [d]
DELTAS.json: {"<arm>_s<seed>": Delta, ...} or a list of {"name":..., "delta":...}.
OUT.json: per name: Delta, F (capped, frozen), F_uncapped (reported only), g_F on the attack grid 2^4..2^21.
"""
import json, os, sys

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "table_forecast.py")).read()
ns = {}
exec(src.split("d=int(sys.argv[1])")[0], ns)  # defines v, pool, held, f, g_F, F

deltas = json.load(open(sys.argv[1]))
if isinstance(deltas, list):
    deltas = {r["name"]: r["delta"] for r in deltas}
d = int(sys.argv[3]) if len(sys.argv) > 3 else 128
grid = [2 ** k for k in range(4, 22)]
out = {"formula": "g_F(N) = 1 - sum_t f_t min(d/(2 n_t(N)), Delta)/Delta; F = min N on round(2^(10+0.01k)) with g_F >= 0.9",
       "d": d, "grid": grid, "cells": {}}
for name, delta in deltas.items():
    Fc, _ = ns["F"](d, float(delta))
    Fu, _ = ns["F"](d, float(delta), False)
    out["cells"][name] = {"Delta": float(delta), "F": int(Fc), "F_uncapped_reported": int(Fu),
                          "band": [int(Fc) / 2, 2 * int(Fc)],
                          "g_F_grid": [round(float(ns["g_F"](N, d, float(delta))), 4) for N in grid]}
    print(name, delta, "F =", int(Fc), "band", (int(Fc) / 2, 2 * int(Fc)))
json.dump(out, open(sys.argv[2], "w"), indent=1)
