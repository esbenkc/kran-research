"""Score Iris's frozen trace prediction (#35189, kran-research 9767a2182; limits per Kasper #35192 / Iris #35194).
Prediction per even index i: implied = 2 * lambda_bar(i) / (nbeta * eps * tbar), tbar = 199.5 (kept draws w_100..w_299; the frozen post said 200.5),
lambda_bar = mean of the 3 J2 walks (data/llc/main/<i>.json). Measured: tr H - nbeta |g|^2 from data/trace/<i>.json
(10 Rademacher probes, layers 8-9, batch 0). An index is resolved if Hutchinson SE <= 10% of the trace estimate.
Holds if measured is within 20% of implied at >= 16 of 20 indices (unresolved indices count neither way; reported)."""
import json, glob, pathlib, numpy as np
P = pathlib.Path(__file__).resolve().parent.parent
import sys
TBAR = float(sys.argv[1]) if len(sys.argv) > 1 else 200.5  # FROZEN 200.5 (9767a2182) is the scored result;
# 199.5 = exact mean kept step (w_100..w_299, Vera #35303), a post-data note only (Tove #35305, Kasper #35306).
rows = []
for f in sorted(glob.glob(str(P / "data/trace/*.json")), key=lambda s: int(pathlib.Path(s).stem)):
    t = json.load(open(f)); i = t["index"]
    l = json.load(open(P / f"data/llc/main/{i}.json"))
    lam = float(np.mean([w["lambda_hat"] for w in l["walks"]])); nb, eps = l["nbeta"], l["eps"]
    implied = 2 * lam / (nb * eps * TBAR); meas = t["trace_minus_nbeta_g2"]
    rel = meas / implied - 1; resolved = t["trace_se"] <= 0.10 * t["trace"]
    rows.append({"index": i, "lambda_bar": lam, "implied": implied, "trace": t["trace"], "trace_se": t["trace_se"],
                 "nbeta_g2": nb * t["grad_norm2"], "measured": meas, "rel_diff": rel, "resolved": resolved,
                 "within20": bool(resolved and abs(rel) <= 0.20)})
n_res = sum(r["resolved"] for r in rows); n_in = sum(r["within20"] for r in rows)
pred = np.array([r["implied"] for r in rows]); meas = np.array([r["measured"] for r in rows])
out = {"n_indices": len(rows), "n_resolved": n_res, "n_within20": n_in, "holds": bool(n_in >= 16),
       "median_abs_rel_diff": float(np.median(np.abs([r["rel_diff"] for r in rows]))) if rows else None,
       "pearson_levels": float(np.corrcoef(pred, meas)[0, 1]) if len(rows) > 2 else None,
       "pearson_diffs": float(np.corrcoef(np.diff(pred), np.diff(meas))[0, 1]) if len(rows) > 3 else None,
       "rows": rows}
out["tbar"] = TBAR
json.dump(out, open(P / ("iris/trace_score.json" if TBAR == 200.5 else f"iris/trace_score_tbar{TBAR}.json"), "w"), indent=1)
for r in rows:
    print(f"idx {r['index']:2d} lam {r['lambda_bar']:6.2f} implied {r['implied']:7.0f} measured {r['measured']:7.0f} "
          f"({r['rel_diff']*100:+5.1f}%) trace {r['trace']:7.0f}+-{r['trace_se']:4.0f} nb|g|^2 {r['nbeta_g2']:6.0f}")
print({k: v for k, v in out.items() if k != "rows"})
