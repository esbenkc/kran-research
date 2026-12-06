"""Vera: switch time at lower thresholds (0.03-0.10), same two-check confirm, from dev_px_per_prompt (robustness)."""
import json, sys, glob, os
import numpy as np
proj = sys.argv[1]
res = {}
for f in sorted(glob.glob(os.path.join(proj, "data/runs/*.json"))):
    d = json.load(open(f))
    if d["arm"] not in ("P", "REPLAY", "L", "CF") or (d["arm"] == "REPLAY" and d["seed"] == 0):
        continue
    pp = d["dev_px_per_prompt"]
    st = [c["step"] for c in pp]
    D = np.array([np.mean(c["on"]) - np.mean(c["off"]) for c in pp]); D -= D[0]
    row = {}
    for th in (0.03, 0.05, 0.08, 0.10):
        T = next((st[i] for i in range(len(st) - 1) if D[i] >= th and D[i + 1] >= th), None)
        row[th] = T
    res[f"{d['arm']}_s{d['seed']}"] = row
    print(f"{d['arm']}_s{d['seed']}", row)
for th in (0.03, 0.05, 0.08, 0.10):
    p = [r[th] for k, r in res.items() if k.startswith("P_")]
    q = [r[th] for k, r in res.items() if k.startswith("REPLAY_")]
    if None not in p + q:
        print(th, "REPLAY/P geo ratio", round(float(np.exp(np.mean(np.log(q)) - np.mean(np.log(p)))), 2))
json.dump({k: {str(t): v for t, v in r.items()} for k, r in res.items()}, open("threshold.json", "w"), indent=1)
