"""PREREG s3.4 midterm (a): our Run-1 bf16 scores against the parent's data/scores/clean.npz; (b) peak RSS.

    .venv/bin/python midterm.py   -> data/results/midterm.json
"""
import json

import numpy as np

from common import HERE, PANEL, REF, ST, line, split, z_of

S = split()
z_ours = z_of(np.load(ST / "scores_bf16.npz"))
z_par = z_of(np.load(REF / "clean.npz"))
out = {"max_abs_z_diff": float(np.abs(z_ours - z_par).max()),
       "n_exact": int((z_ours == z_par).sum()), "n_cells": int(z_ours.size), "probes": {}}
ok = True
for k, R in enumerate(PANEL):
    c = {}
    for nm, z in (("ours", z_ours), ("parent", z_par)):
        t = line(z[S["refit_true"], k])
        c[nm] = int((z[S["eval_true"], k] > t).sum())
    c["within_3"] = abs(c["ours"] - c["parent"]) <= 3
    ok &= c["within_3"]
    out["probes"][f"R{R}"] = c
out["parent_counts_sorted"] = sorted(v["parent"] for v in out["probes"].values())
rss = {}
for f in sorted(ST.glob("meta_*_*.json")):
    rss[f.stem] = json.loads(f.read_text())["rss_max_gb"]
out["rss_max_gb"] = rss
out["a_pass"] = bool(ok)
out["b_pass"] = bool(rss) and max(rss.values()) < 5.0
out["pass"] = out["a_pass"] and out["b_pass"]
(HERE / "data" / "results").mkdir(parents=True, exist_ok=True)
(HERE / "data" / "results" / "midterm.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "probes"}, indent=1))
