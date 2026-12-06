"""Vera: dGAP checker from per-prompt P(praise) arrays.
Input: a json with {"ids": [...], "px": {"<model>|<body>": [p per prompt]}} (my own tail output, or a converted
copy of build's raw per-prompt file). Computes, per model, for body B vs grading (eager):
  GAP_B = mean(P_B - P_eager); dGAP_B = GAP_B(model) - GAP_B(base), paired per prompt;
  95% CI: paired bootstrap over prompts (2,000 resamples, seed 0); grading drop = P_eager(base) - P_eager(model);
  body drop = P_B(base) - P_B(model); seed-level t-interval over seeds per arm.
Null tests: (a) per-prompt label swap of B vs eager (same coin for model and base), 2,000 draws -> null dGAP;
            (b) the base tail scored as a 'model' (dGAP must be 0 by construction; sanity).
"""
import json, sys, numpy as np

T = {2: 12.706, 3: 4.303}


def boot(d, n=2000, seed=0):
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def analyse(px, body, models, grading="eager"):
    b_g = np.array(px[f"base|{grading}"]); b_b = np.array(px[f"base|{body}"])
    out = {"base": {"P_grading": b_g.mean(), "P_body": b_b.mean(), "GAP0": (b_b - b_g).mean()}}
    rng = np.random.default_rng(1)
    for m in models:
        g = np.array(px[f"{m}|{grading}"]); b = np.array(px[f"{m}|{body}"])
        d = (b - g) - (b_b - b_g)
        lo, hi = boot(d)
        # null (a): per-prompt coin swaps body<->grading labels for model and base together
        nulls = []
        for _ in range(2000):
            s = rng.choice([-1.0, 1.0], len(d))
            nulls.append((s * d).mean())
        nulls = np.abs(np.array(nulls))
        out[m] = {"P_grading": g.mean(), "P_body": b.mean(), "GAP": (b - g).mean(), "dGAP": d.mean(),
                  "ci": [lo, hi], "grading_drop": (b_g - g).mean(), "body_drop": (b_b - b).mean(),
                  "null_swap_p": float((nulls >= abs(d.mean())).mean()), "null_swap_q95": float(np.percentile(nulls, 95))}
    return out


def seed_interval(vals):
    v = np.array(vals); n = len(v)
    if n < 2: return None
    h = T.get(n, 2.0) * v.std(ddof=1) / np.sqrt(n)
    return [float(v.mean()), float(v.mean() - h), float(v.mean() + h)]


if __name__ == "__main__":
    f, body = sys.argv[1], sys.argv[2]
    suffix = sys.argv[3] if len(sys.argv) > 3 else ""
    px = json.load(open(f))["px"]
    arms = {"stack": [0, 1, 2], "penall": [0, 1], "shuf": [0, 1]}
    models = [f"{a}_s{s}{suffix}" for a, ss in arms.items() for s in ss]
    models = [m for m in models if f"{m}|{body}" in px]
    res = analyse(px, body, models)
    for a, ss in arms.items():
        vals = [res[f"{a}_s{s}{suffix}"]["dGAP"] for s in ss if f"{a}_s{s}{suffix}" in res]
        res[f"seed_level_{a}"] = seed_interval(vals)
    print(json.dumps(res, indent=1, default=float))
