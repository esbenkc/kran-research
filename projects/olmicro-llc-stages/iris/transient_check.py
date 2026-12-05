"""Is each SGLD walk still in its early, linear transient? Theory (free diffusion, c_i t << 1 for nearly all
directions; spring eps*gamma*T = 0.036): E[L(w_t) - L0] ~ (eps t / 2) (tr H - nbeta |g|^2) grows LINEARLY in t,
so lambda_hat (mean over kept t = 101..300) measures a Hessian-trace-type quantity, not the LLC. Prediction for a
pure linear ramp: halves gap = (mean t in 201..300 - mean t in 101..200) / mean t in 101..300 = 100/200.5 = 0.499.
Checks per walk: halves gap; R^2 of a straight line through (t, L_t - L0) on t = 1..300; curvature share."""
import json, glob, numpy as np, pathlib
P = pathlib.Path(__file__).resolve().parent.parent
rows = []
for f in sorted(glob.glob(str(P / "data/llc/main/*.json")), key=lambda s: int(pathlib.Path(s).stem)):
    d = json.load(open(f))
    for w in d["walks"]:
        y = np.asarray(w["losses"], float) - w["L0"]; t = np.arange(1, len(y) + 1)
        A = np.vstack([t, np.ones_like(t)]).T; coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
        r2 = 1 - float(((y - A @ coef) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())
        q = np.polyfit(t, y, 2)
        rows.append({"index": d["index"], "seed": w["seed"], "gap": w["settle_gap"], "r2_line": r2,
                     "slope_per_step": float(coef[0]), "quad_over_lin_at_300": float(q[0] * 300 / q[1]) if q[1] else None})
g = np.array([r["gap"] for r in rows]); r2 = np.array([r["r2_line"] for r in rows])
out = {"pred_gap_linear": 100 / 200.5, "n_walks": len(rows), "gap_median": float(np.median(g)),
       "gap_iqr": [float(np.percentile(g, 25)), float(np.percentile(g, 75))], "r2_line_median": float(np.median(r2)),
       "r2_line_min": float(r2.min()), "rows": rows}
json.dump(out, open(P / "iris/transient_check.json", "w"), indent=1)
print({k: v for k, v in out.items() if k != "rows"})
