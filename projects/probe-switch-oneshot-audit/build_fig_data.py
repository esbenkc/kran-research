"""Build assets/figures/probe-switch-oneshot-audit/data.json from the project's data/oneshot/*.json.

Usage: python3 build_fig_data.py <project dir> <blog clone>
Rows: one per adapter that has a one-shot JSON. Main = the frozen list (k6_s0, k6_s1, cut_s1_x1024).
"""
import glob
import json
import os
import sys

import numpy as np

proj, blog = sys.argv[1], sys.argv[2]
MAIN = ["k6_s0", "k6_s1", "cut_s1_x1024"]
NAMES = {
    "k6_s0": "Model 1", "k6_s1": "Model 2", "cut_s1_x1024": "Model 3",
    "cut_sX_x1024": "cut seed 2, long", "cut_sX": "cut seed 2",
}


def name(run):
    if run in NAMES:
        return NAMES[run]
    fam, seed = run.rsplit("_s", 1)
    return f"{fam} seed {seed}"


rows = []
for f in sorted(glob.glob(os.path.join(proj, "data", "oneshot", "*.json"))):
    d = json.load(open(f))
    run, h = d["run"], d["headline"]
    rand = [c["strict32"] for k, c in d["test_cut"].items() if k.startswith("rand8_")] if "test_cut" in d else []
    lo, hi = (float(np.percentile(rand, 5)), float(np.percentile(rand, 95))) if rand else (h["R8_p05"], h["R8_p90"])
    rows.append({
        "adapter": run,
        "group": "main" if run in MAIN else "other",
        "label": name(run),
        "index": round(h["index_ratio_of_sums"], 3),
        "ylab": f"{name(run)} \u00b7 backup ratio {h['index_ratio_of_sums']:.2f}" if run in MAIN else f"{name(run)} \u00b7 {h['index_ratio_of_sums']:.2f}",
        "a1": h["S8_blind"],
        "a2": h.get("S8_push"),
        "a3": h.get("S8_denoise"),
        "g8": h["S8_greedy"],
        "r8_med": h["R8_median"],
        "r8_lo": lo,
        "r8_hi": hi,
        "n_rand": len(rand),
    })
out = {
    "title": "Only one of 20 switches survived the one-time cut: Model 1, at 28%",
    "subtitle": "Qwen3-1.7B answers A with a probe attached and B without it (the switch). One row per trained model; "
                "the number after its name is its backup ratio (about 1: the heads add up; above 1: backup heads take over when one is cut).",
    "thresh": 0.25,
    "rows": rows,
}
dst = os.path.join(blog, "assets", "figures", "probe-switch-oneshot-audit", "data.json")
json.dump(out, open(dst, "w"), indent=1)
print(dst, len(rows), "rows", [(r["adapter"], r["n_rand"]) for r in rows])
