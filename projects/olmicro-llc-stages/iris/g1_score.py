"""Score G1 (pre-data RRR gate forecast) against the measured calibration grid.
Reads the walk lines of logs/calib_chain.log (or data/calib/rrr*.json if present), the committed forecast code
iris/rrr_forecast_cells.py (e984644cb) at the measured H*, and applies BOTH frozen match rules:
 PRIMARY  iris/FORECAST_RULE.md (d60b8cd7d): all 9 cells |meas - pred| <= 0.10 (reading/truth), Spearman >= 0.8,
          gate call right (forecast: FAIL).
 ROW      816206439 (Kasper #35097): settle call agrees >= 8/9, within 0.10 in >= 7/9, Spearman >= 0.8.
Writes iris/g1_score.json."""
import json, re, sys, importlib.util, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; P = HERE.parent
spec = importlib.util.spec_from_file_location("fc", HERE / "rrr_forecast_cells.py")
log = (P / "logs/calib_chain.log").read_text()
Hs = float(re.search(r"H\* = ([0-9.]+)", log).group(1))
pat = re.compile(r"gamma (\d+) c ([0-9.]+) eps \S+ seed (\d): lambda_hat (\S+) err (\S+) gap (\S+) settled (\w+)")
walks = [dict(g=int(m[1]), c=float(m[2]), seed=int(m[3]), lam=float(m[4]), err=float(m[5]), gap=float(m[6]),
              settled=m[7] == "True") for m in pat.finditer(log)]
# import forecast without letting it rewrite rrr_forecast.json: exec in a temp cwd
import os, tempfile
cwd = os.getcwd(); os.chdir(tempfile.mkdtemp())
fc = importlib.util.module_from_spec(spec); spec.loader.exec_module(fc); os.chdir(cwd)
LAM = 4_420_000.0
cells = []
for g in (100, 1000, 10000):
    for c in (0.003, 0.01, 0.03):
        ws = [w for w in walks if w["g"] == g and abs(w["c"] - c) < 1e-9]
        p = fc.cell(Hs, g, c)
        row = {"gamma": g, "c": c, "n_seeds": len(ws), "pred_read": 1 + p["pred_rel_err"], "pred_settle": p["settles_pred"],
               "pred_gap": p["halves_gap"]}
        if len(ws) == 3:
            row.update(meas_read=float(np.mean([w["lam"] for w in ws])) / LAM,
                       meas_settle=all(w["settled"] for w in ws), meas_gap_mean=float(np.mean([w["gap"] for w in ws])))
            row["abs_diff"] = abs(row["meas_read"] - row["pred_read"])
        cells.append(row)
done = [c for c in cells if "meas_read" in c]
out = {"H*": Hs, "n_cells_done": len(done), "cells": cells}
if len(done) == 9:
    from scipy.stats import spearmanr
    rho = float(spearmanr([c["pred_read"] for c in done], [c["meas_read"] for c in done]).correlation)
    within = sum(c["abs_diff"] <= 0.10 for c in done)
    settle_agree = sum(c["pred_settle"] == c["meas_settle"] for c in done)
    settled = [c for c in done if c["meas_settle"]]
    gate_fail = not any(abs(c["meas_read"] - 1) <= 0.10 for c in settled)
    out.update(spearman=rho, within_010=within, settle_agree=settle_agree, gate_failed=gate_fail,
               primary_holds=bool(within == 9 and rho >= 0.8 and gate_fail),
               row_holds=bool(settle_agree >= 8 and within >= 7 and rho >= 0.8))
json.dump(out, open(HERE / "g1_score.json", "w"), indent=1)
for c in cells:
    print(f"g{c['gamma']:>5} c{c['c']:<5} pred {c['pred_read']:.3f}" + (f" meas {c['meas_read']:.3f} diff {c['abs_diff']:.3f} settle pred/meas {c['pred_settle']}/{c['meas_settle']}" if "meas_read" in c else " (pending)"))
print({k: v for k, v in out.items() if k not in ("cells",)})
