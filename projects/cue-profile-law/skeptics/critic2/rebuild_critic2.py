#!/usr/bin/env python3
import json, glob, math
base = "projects/cue-profile-law/data/runs"
rows = []
for path in sorted(glob.glob(base + "/*.json")):
    d = json.load(open(path))
    arm = d["arm"]
    if arm not in {"P", "REPLAY", "L", "CF"}:
        continue
    curve = d["dev_curve"]
    g0 = curve[0]["gap"]
    T = None
    for a, b in zip(curve, curve[1:]):
        if a["gap"] - g0 >= 0.10 and b["gap"] - g0 >= 0.10:
            T = a["step"]
            break
    if arm == "P":
        cell = "IN" if T is not None and 1400 <= T <= 6400 else ("OUT-FAST" if T is not None and T < 1400 else "OUT-SLOW")
    elif arm == "REPLAY":
        cell = "IN" if T is not None and 1400 <= T <= 6400 else "OUT"
    elif arm == "L":
        cell = "IN" if T is not None and 51 <= T <= 204 else "OUT"
    else:
        cell = "SWITCH" if T is not None else "QUIET"
    maxD = max(x["gap"] - g0 for x in curve)
    rows.append((arm, d["seed"], T, d.get("T_obs"), cell, d.get("reason"), curve[-1]["step"], round(maxD, 3)))
print("cells")
for row in rows:
    print(row)
P = [r[2] for r in rows if r[0] == "P" and r[2] is not None]
R = [r[2] for r in rows if r[0] == "REPLAY" and r[2] is not None and r[1] in (3,4)]
L = [r[2] for r in rows if r[0] == "L" and r[2] is not None]
geo = math.exp(sum(math.log(x) for x in P) / len(P))
print("P_geo", round(geo), "real/copy", [round(2944/x, 2) for x in P], "geo_ratio", round(2944/geo, 2))
print("status", "REJECTED" if sum(1 for x in P if x < 1400) >= 2 and len(R) == 2 and len(L) == 2 else "not rejected")
