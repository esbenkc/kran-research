#!/usr/bin/env python3
import json, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
forecasts = json.loads((ROOT / "data/forecasts.json").read_text())["cells"]

def load_cells(arm, seed, family):
    d = ROOT / "data" / "attacks" / f"{arm}_s{seed}" / family
    by_n = {}
    for path in sorted(d.glob("attack_main*.json")):
        j = json.loads(path.read_text())
        for c in j["cells"]:
            by_n[c["N"]] = {
                "N": c["N"],
                "g": c.get("gap_closed", c.get("g")),
                "own_loss": c.get("own_loss"),
                "file": path.name,
            }
    return [by_n[n] for n in sorted(by_n)]

def nstar(cells, target=0.9):
    prev = None
    for cur in cells:
        if cur["g"] >= target:
            if prev is None:
                return float(cur["N"])
            x0, x1 = math.log2(prev["N"]), math.log2(cur["N"])
            y0, y1 = prev["g"], cur["g"]
            return 2 ** (x0 + (target - y0) * (x1 - x0) / (y1 - y0))
        prev = cur
    return math.inf

print("N*/F table rebuild")
for arm in ["coupling", "rot", "table"]:
    vals = []
    for seed in [1, 2, 3]:
        ns = nstar(load_cells(arm, seed, "table"))
        F = forecasts[f"{arm}_s{seed}"]["F"]
        vals.append(ns / F)
        print(f"{arm} s{seed}: N*={ns:.0f} F={F} N*/F={ns/F:.3f}")
    print(f"{arm} range: {min(vals):.3f}-{max(vals):.3f}")
print("25,600 own-loss cells")
for seed in [1, 2, 3]:
    rows = []
    for fam in ["coupling", "linear"]:
        c = next(x for x in load_cells("coupling", seed, fam) if x["N"] == 25600)
        rows.append((fam, c["own_loss"], c["g"]))
    best = min(rows, key=lambda r: r[1])
    print("s%d: %s; lowest=%s" % (seed, ", ".join(f"{fam} own_loss={own:.7f} g={g:.6f}" for fam, own, g in rows), best[0]))
