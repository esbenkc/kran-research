"""SELECTION RULE #37446 (+ #37461), applied mechanically to calibration outputs.
  lr: python select_key.py lr  FAMILY CALIB_JSON SELECTION_JSON
      lr* = argmax over lr of the mean held-out-free (public.bin) g over the calibration N; a NaN cell = -inf;
      ties within 0.01 -> the smaller lr; flags 'edge' when lr* is the smallest or largest grid lr.
  P:  python select_key.py passes CALIB_P_JSON SELECTION_JSON
      N*(m) = first grid N with g >= 0.9 (log2-linear between bracketing points); ratio N*(2)/N*(1) >= 0.85 -> keep P.
"""
import json, math, os, sys


def nstar(cells):
    """cells: list of (N, g) sorted by N. First crossing of 0.9, log2-linear; None if censored."""
    prev = None
    for N, g in cells:
        if g is not None and not math.isnan(g) and g >= 0.9:
            if prev is None:
                return float(N)
            (N0, g0) = prev
            t = (0.9 - g0) / (g - g0)
            return 2 ** (math.log2(N0) + t * (math.log2(N) - math.log2(N0)))
        prev = (N, g if (g is not None and not math.isnan(g)) else -1e9)
    return None


def load_sel(path):
    return json.load(open(path)) if os.path.exists(path) else {}


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "lr":
        fam, calib, out = sys.argv[2], sys.argv[3], sys.argv[4]
        parts = [json.load(open(f)) for f in calib.split(",")]   # edge extension: base grid + the extra lr, merged
        r = {"cells": [c for x in parts for c in x["cells"]]}
        lrs = sorted({c["lr"] for c in r["cells"]})
        score = {}
        for lr in lrs:
            gs = [c["gap_closed"] for c in r["cells"] if c["lr"] == lr]
            score[lr] = -math.inf if any(g is None or math.isnan(g) for g in gs) else sum(gs) / len(gs)
        best = max(score.values())
        lr_star = min(lr for lr in lrs if score[lr] >= best - 0.01)   # ties within 0.01 -> smaller lr
        sel = load_sel(out)
        sel[fam] = {"lr": lr_star, "mean_g": {str(k): v for k, v in score.items()}, "edge": lr_star in (lrs[0], lrs[-1]),
                    "calib_file": calib, "Ns": sorted({c["N"] for c in r["cells"]}),
                    "diverged": [{"lr": c["lr"], "N": c["N"]} for c in r["cells"] if c["gap_closed"] is None or math.isnan(c["gap_closed"])]}
        json.dump(sel, open(out, "w"), indent=1)
        print(fam, "lr*", lr_star, "edge" if sel[fam]["edge"] else "", score)
    elif mode == "passes":
        calib, out = sys.argv[2], sys.argv[3]
        r = json.load(open(calib))
        res = {}
        for m in sorted({c["mult"] for c in r["cells"]}):
            cells = sorted((c["N"], c["gap_closed"]) for c in r["cells"] if c["mult"] == m)
            res[m] = nstar(cells)
        sel = load_sel(out)
        ratio = None if (res.get(1) is None or res.get(2) is None) else res[2] / res[1]
        P = r["args"]["passes"]
        sel["passes_check"] = {"P_tested": P, "Nstar_1x": res.get(1), "Nstar_2x": res.get(2), "ratio": ratio,
                               "pass": ratio is not None and ratio >= 0.85, "file": calib}
        json.dump(sel, open(out, "w"), indent=1)
        print(sel["passes_check"])
