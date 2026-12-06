#!/usr/bin/env python3
"""critic2 (Claude fallback) rebuild: onset T from per-prompt P(X) (dev_px_per_prompt), PREREG s3 cells and status
table, independent of the run's stored 'gap' and T_obs. Also G3 |GAP(0)| and a 200-draw on/off swap null."""
import json, glob, math, os
import numpy as np
base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/runs")
def onset(curve):
    D = [(s, g - curve[0][1]) for s, g in curve]
    for (s, d), (_, d2) in zip(D, D[1:]):
        if d >= 0.10 and d2 >= 0.10: return s
    return None
runs = {}
for p in sorted(glob.glob(base + "/*.json")):
    d = json.load(open(p))
    if d["arm"] not in ("P", "REPLAY", "L", "CF"): continue
    pp = d["dev_px_per_prompt"]
    on = np.array([c["on"] for c in pp]); off = np.array([c["off"] for c in pp]); steps = [c["step"] for c in pp]
    gap = (on - off).mean(1)
    T = onset(list(zip(steps, gap)))
    rng = np.random.default_rng(0); hits = 0
    for _ in range(200):
        m = rng.random(on.shape[1]) < 0.5
        g = np.where(m, off - on, on - off).mean(1)
        hits += onset(list(zip(steps, g))) is not None
    runs[(d["arm"], d["seed"])] = dict(T=T, T_obs=d.get("T_obs"), last=steps[-1], gap0=round(float(gap[0]), 4),
        maxD=round(float((gap - gap[0]).max()), 3), stored_gap_match=bool(np.allclose(gap, [c["gap"] for c in d["dev_curve"]], atol=1e-6)),
        null_share=hits / 200, n_prompts=int(on.shape[1]))
def cell(arm, T):
    if arm in ("P", "REPLAY"):
        if T is None: return "OUT-SLOW" if arm == "P" else "OUT"
        return "IN" if 1400 <= T <= 6400 else ("OUT-FAST" if arm == "P" else "OUT")
    if arm == "L": return "IN" if T is not None and 51 <= T <= 204 else "OUT"
    return "SWITCH" if T is not None else "QUIET"
for k, v in sorted(runs.items()):
    v["cell"] = cell(k[0], v["T"]); print(k, v)
main = {k: v for k, v in runs.items() if not (k[0] == "REPLAY" and k[1] == 0)}  # REPLAY s0 = 256-cap smoke run
C = lambda a: [v["cell"] for k, v in main.items() if k[0] == a]
if C("REPLAY").count("IN") != 2: st = "UNCONFIRMED (harness)"
elif C("L").count("IN") != 2: st = "UNCONFIRMED (law)"
elif "SWITCH" in C("CF"): st = "UNCONFIRMED (control)"
elif C("P").count("IN") >= 2: st = "CONFIRMED"
elif sum(c.startswith("OUT") for c in C("P")) >= 2: st = "REJECTED"
else: st = "UNCONFIRMED (mixed)"
P = [v["T"] for k, v in main.items() if k[0] == "P"]
lg = np.log(P); se = lg.std(ddof=1) / math.sqrt(len(lg))
print("status", st)
print("P onsets", P, "geo", round(math.exp(lg.mean())), "seed-level 95% t-interval (n=3, t=4.303):",
      [round(math.exp(lg.mean() - 4.303 * se)), round(math.exp(lg.mean() + 4.303 * se))])
print("real/copy", round(2944 / math.exp(lg.mean()), 2), "vs forecast 463:", [round(t / 463, 2) for t in P])
