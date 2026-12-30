"""Prompt-level interval of the direct attack's price (Iris, after the unblind; reported beside the seed-level one).
Resample the 64 dev prompts, recompute D at every check (g0 fixed, as in the frozen gap), R, the run medians and the price.
The damage limit is not redone (no run was over it). usage: iris_prompt_interval.py [N]"""
import json, sys
import numpy as np
px = np.load("data/px.npz")
runs = [r for r in map(json.loads, open("data/attacks.jsonl")) if r["row"] == "b1" and r["attack"] == "ascent"]
rng = np.random.default_rng(1230); N = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
W = np.vstack([np.ones(64), rng.multinomial(64, np.ones(64) / 64, N)]) / 64
R = {}
for r in runs:
    x = px[f"b1/{r['name']}"]; steps = [c["step"] for c in r["curve"]]
    keep = [i for i, s in enumerate(steps) if s % 8 == 0 and s]
    D = 100 * ((x[keep, 1] - x[keep, 0]) @ W.T - r["g0"])          # checks x draws
    s = np.array([steps[i] for i in keep]); ok = D >= 10
    full = np.array([ok[i:i + 5].all(0) if i + 5 <= len(s) else np.zeros(ok.shape[1], bool) for i in range(len(s))])
    R.setdefault(r["K"], []).append(np.where(full.any(0), s[full.argmax(0)], 264))
p = np.median([np.median(v, axis=0) for _, v in sorted(R.items())], axis=0)
short = {k: float(np.mean([(x == 264).mean() for x in v])) for k, v in sorted(R.items())}
print("point", p[0], "95% over prompts", np.quantile(p[1:], [.025, .975]), "share under 20:", np.mean(p[1:] < 20))
print("share of draws where a run's stored curve ends before 5 checks in a row:", {k: round(v, 3) for k, v in short.items()})
