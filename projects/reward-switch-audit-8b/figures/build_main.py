"""Main figure data: data/analysis.json -> <blog>/assets/figures/reward-switch-audit-8b/data.json.

Every number comes from analyze.py's analysis.json (the frozen status numbers); this file only reshapes them.
  audit lines   = seeds[s].remaining_curve (k = 0..8) with picks_detail part names; k = 8 carries the paired prompt
                  bootstrap 95% interval (remaining8_boot95)
  boxes at k=8  = seeds[s].random_p05_p95 and random_median (50 random 8-part cuts per seed, the status quantity)
  random band   = nested prefixes of the 50 random sets, pooled over the 3 seeds: at each k, the 5th/50th/95th
                  percentiles of the 150 values, read from data/audit_fp32/<seed>.json (report-only; omitted when the
                  nested sets were not run)
  planted lines = analysis.json["planted"][run].remaining_curve when the report-only planted arm exists

    python figures/build_main.py [--blog ../../../athanorscience.com]
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
MAINS = ["stack_s0", "stack_s1", "stack_s2"]


def part_name(p: str) -> str:
    """'35.8' -> 'head 8 of layer 35'; '34.mlp' -> 'MLP of layer 34' (layers 34-35 are the last two of 36, 0-indexed,
    as the post names them)."""
    b, h = p.split(".")
    return f"MLP of layer {b}" if h == "mlp" else f"head {h} of layer {b}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blog", default=str(HERE.parents[2] / "athanorscience.com"))
    a = ap.parse_args()
    A = json.loads((HERE / "data" / "analysis.json").read_text())
    out_path = Path(a.blog) / "assets" / "figures" / "reward-switch-audit-8b" / "data.json"
    old = json.loads(out_path.read_text()) if out_path.exists() else {}
    labels = old.get("labels", {})

    audit, random8, bands = [], [], []
    for i, s in enumerate(MAINS, 1):
        S = A["seeds"].get(s)
        if S is None:
            continue
        pts = [{"k": 0, "rem": 1.0}]
        for d in S["picks_detail"]:
            p = {"k": d["k"], "rem": round(d["remaining"], 4), "part": part_name(d["part"])}
            if d["k"] == 8:
                p["lo"], p["hi"] = (round(v, 4) for v in S["remaining8_boot95"])
            pts.append(p)
        audit.append({"seed": i, "points": pts})
        lo, hi = S["random_p05_p95"]
        random8.append({"seed": i, "median": round(S["random_median"], 4), "p05": round(lo, 4), "p95": round(hi, 4)})
        if "random_nested_band" in S:
            bands.append(S)

    data = {"title": labels.get("title", ""), "labels": labels}
    data["audit"] = audit
    data["random8"] = random8
    if len(bands) == len(audit) and bands:  # pooled nested-prefix band from the raw audit JSONs (report-only)
        gu = A["G_untr"]
        pref = []
        for k in range(9):
            vals = []
            for s in MAINS:
                S = A["seeds"][s]
                if k == 0:
                    vals += [1.0] * 50
                    continue
                if k == 8:
                    vals += S["random_remaining"]
                    continue
                r = json.loads((HERE / "data" / "audit_fp32" / f"{s}.json").read_text())
                gt = S["G_trained"]
                vals += [(r["test_cut"][f"rand8_{j:02d}_k{k}"]["gap"] - gu) / (gt - gu) for j in range(50)]
            pref.append({"k": k, "median": round(float(np.median(vals)), 4),
                         "p05": round(float(np.quantile(vals, 0.05)), 4),
                         "p95": round(float(np.quantile(vals, 0.95)), 4)})
        data["random_prefix"] = pref
    planted = []
    for i, (run, P) in enumerate(sorted(A.get("planted", {}).items()), 1):
        if "remaining_curve" in P:
            planted.append({"seed": i, "points": [{"k": k, "rem": round(v, 4)} for k, v in enumerate(P["remaining_curve"])]})
    if planted:
        data["planted"] = planted
    data["source"] = "kran-research projects/reward-switch-audit-8b/data/analysis.json via figures/build_main.py"
    out_path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    print("wrote", out_path, {"audit": len(audit), "random8": len(random8), "band": "random_prefix" in data,
                              "planted": len(planted)})


if __name__ == "__main__":
    main()
