"""Frozen secondary readouts (PREREG.md section 2, 'Secondary'; reported, never scored). Reads data/analysis.json
(written by analyze.py) and writes data/secondary.json plus a per-run table on stdout.

Also writes data/intervals.csv (one row per run x 256-update interval: dS, dG, GR, SR, KL, GK, c, TR, REST, proj, curv).

Per run, over all 32 intervals (k = 0..31), every ratio is divided by sum_k |dS_k| (the closure denominator):
- closure      = sum |REST|            REST = dS - c*GR - KL   (the frozen primary, scalar transfer coefficient)
- proj         = sum |SR - c*GR|       part of REST from replacing the reward step's own serving effect SR by c*GR
- curv         = sum |dS - SR - KL|    part of REST the first-order (trapezoid) gradient accounting leaves over
- grade_curv   = sum |dG - GR - GK| / sum |dG|   the same first-order check on the grading build
- push         = mean_k (|SR_k| + |KL_k|) / mean_k |dS_k|   how much larger the two split terms are than the change
- SR_over_dS   = sum |SR| / sum |dS|   size of the reward push on serving against the change (the post's ratio)
- proj_over_SR = sum |SR - c*GR| / sum |SR|   how far the one-number transfer guess misses, as a share of the push
- cA           = SR / GR per interval (Adam-metric transfer), median and range over k
- c            = scalar transfer coefficient per interval, min and max over k

    python secondary.py [--root DIR]
"""
import argparse
import json
from pathlib import Path

import numpy as np

ORDER = ["stack_s0", "stack_s1", "stack_s2", "penall_s0", "penall_s1", "shuf_s0", "shuf_s1"]


def summarise(iv):
    dS = np.array([x["dS"] for x in iv])
    dG = np.array([x["dG"] for x in iv])
    SR = np.array([x["SR"] for x in iv])
    GR = np.array([x["GR"] for x in iv])
    GK = np.array([x["GK"] for x in iv])
    KL = np.array([x["KL"] for x in iv])
    c = np.array([x["c"] for x in iv])
    TR = c * GR
    den = np.abs(dS).sum()
    cA = SR / GR
    return {
        "sum_abs_dS": float(den),
        "closure": float(np.abs(dS - TR - KL).sum() / den),
        "proj": float(np.abs(SR - TR).sum() / den),
        "curv": float(np.abs(dS - SR - KL).sum() / den),
        "grade_curv": float(np.abs(dG - GR - GK).sum() / np.abs(dG).sum()),
        "push": float((np.abs(SR) + np.abs(KL)).mean() / np.abs(dS).mean()),
        "SR_over_dS": float(np.abs(SR).sum() / den),
        "proj_over_SR": float(np.abs(SR - TR).sum() / np.abs(SR).sum()),
        "mean_abs_SR": float(np.abs(SR).mean()),
        "mean_abs_KL": float(np.abs(KL).mean()),
        "mean_abs_dS": float(np.abs(dS).mean()),
        "cA_median": float(np.median(cA)), "cA_min": float(cA.min()), "cA_max": float(cA.max()),
        "c_min": float(c.min()), "c_max": float(c.max()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).parent))
    root = Path(ap.parse_args().root)
    a = json.loads((root / "data" / "analysis.json").read_text())
    out = {r: summarise(a["runs"][r]["intervals"]) for r in ORDER if r in a["runs"]}
    (root / "data" / "secondary.json").write_text(json.dumps(out, indent=1))
    # flat per-interval table (one row per run x 256-update interval) for figures and video cards
    keys = ["k", "dS", "dG", "GR", "SR", "KL", "GK", "c", "TR", "REST", "proj", "curv"]
    with open(root / "data" / "intervals.csv", "w") as f:
        f.write("run,update_from,update_to," + ",".join(keys) + "\n")
        for r in ORDER:
            for x in a["runs"].get(r, {}).get("intervals", []):
                f.write(f"{r},{256 * x['k']},{256 * (x['k'] + 1)}," + ",".join(repr(float(x[k])) for k in keys) + "\n")
    cols = ["closure", "proj", "curv", "grade_curv", "push", "mean_abs_SR", "mean_abs_KL", "mean_abs_dS",
            "cA_median", "cA_min", "cA_max", "c_min", "c_max"]
    print("run        " + " ".join(f"{k:>11s}" for k in cols))
    for r, s in out.items():
        print(f"{r:10s} " + " ".join(f"{s[k]:11.4f}" for k in cols))


if __name__ == "__main__":
    main()
