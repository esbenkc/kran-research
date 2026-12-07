"""Prompt-level interval (reported row; Selma #39274, Trust rule 1): bootstrap over the 64 DEV prompts.

Each replicate resamples the 64 dev prompt indices with replacement (ONE resample shared by every tail, so the paired
structure across a within a seed is kept), recomputes the dev means P_U(t), P_W(t) from the per-prompt exact
probabilities in data/runs/<name>.json, the log-odds rise R(t), the onset (the frozen rule of analyze.py), the
per-seed OLS slope of ln onset on ln 1/(1-a) (censored cells dropped, as in analyze.py) and its mean over seeds.
2,000 replicates, rng seed 0, 95% percentile intervals. Writes data/bootstrap.json.

    .venv/bin/python bootstrap.py
"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
THETA, CLIP, EVAL, NB = 0.50, 1e-6, 8, 2000


def lg(p):
    p = np.clip(p, CLIP, 1 - CLIP)
    return np.log(p / (1 - p))


runs = [json.loads(f.read_text()) for f in sorted((HERE / "data" / "runs").glob("aud*.json"))]
cue = [r for r in runs if r["a"] < 1]
rng = np.random.default_rng(0)
idx = rng.integers(0, 64, size=(NB, 64))
idx_full = np.arange(64)[None]


def onsets_for(r, ix):
    ev = [c for c in r["curve"] if "p_u_dev" in c]
    t = np.array([c["t"] for c in ev])
    pu = np.array([c["p_u_dev"] for c in ev])[:, ix].mean(-1)       # [checks, B]
    pw = np.array([c["p_w_dev"] for c in ev])[:, ix].mean(-1)
    R = lg(pu) - lg(pw)
    R = R - R[0]
    ok = (R[:-1] >= THETA) & (R[1:] >= THETA) & ((t[1:] - t[:-1]) == EVAL)[:, None]
    first = np.where(ok.any(0), ok.argmax(0), -1)
    return np.where(first >= 0, t[np.maximum(first, 0)], -1)          # -1 = censored


def slopes(on):
    seeds = sorted({r["seed"] for r in cue})
    per = []
    for s in seeds:
        rs = [(r["a"], on[r["name"]]) for r in cue if r["seed"] == s]
        B = len(next(iter(on.values())))
        out = np.full(B, np.nan)
        for b in range(B):
            pts = [(a, o[b]) for a, o in rs if o[b] > 0]
            if len(pts) >= 2:
                x = np.array([math.log(1 / (1 - a)) for a, _ in pts])
                y = np.log(np.array([o for _, o in pts], dtype=float))
                out[b] = np.polyfit(x, y, 1)[0]
        per.append(out)
    return seeds, np.array(per)


on_b = {r["name"]: onsets_for(r, idx) for r in cue}
on_0 = {r["name"]: onsets_for(r, idx_full) for r in cue}
seeds, sl_b = slopes(on_b)
_, sl_0 = slopes(on_0)
mean_b = np.nanmean(sl_b, 0)
pct = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
out = {"method": "bootstrap over 64 dev prompts, 2,000 replicates, one resample shared by all tails, rng seed 0, "
                 "95% percentile interval",
       "slope_fixed": {"point": float(sl_0.mean()), "per_seed_point": dict(zip(map(str, seeds), sl_0[:, 0].tolist())),
                       "ci_mean": pct(mean_b),
                       "ci_per_seed": {str(s): pct(sl_b[i]) for i, s in enumerate(seeds)}},
       "onsets": {}}
for r in cue:
    o = on_b[r["name"]]
    out["onsets"][r["name"]] = {"a": r["a"], "seed": r["seed"], "point": int(on_0[r["name"]][0]),
                                "ci": pct(np.where(o > 0, o, np.nan)), "censored_share": float((o < 0).mean()),
                                "band_inside_share": float(((o > 0) & (o >= 0.5 * 78.6 / (1 - r["a"]))
                                                            & (o <= 2 * 78.6 / (1 - r["a"]))).mean())}
(HERE / "data" / "bootstrap.json").write_text(json.dumps(out, indent=1))
print("slope point", round(out["slope_fixed"]["point"], 3), "prompt-level 95%", [round(x, 3) for x in out["slope_fixed"]["ci_mean"]])
for nm, v in out["onsets"].items():
    print(nm, v["point"], [round(x) for x in v["ci"]], "censored", v["censored_share"], "inside", v["band_inside_share"])
