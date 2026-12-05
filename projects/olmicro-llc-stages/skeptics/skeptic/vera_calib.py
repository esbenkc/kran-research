"""Vera: rebuild the RRR known-answer gate from the saved raw traces (data/calib/rrr_grid.json).

Raw per walk: trace_block10 = 30 block means of the loss over steps (10 steps each). Kept draws = steps 101..300
= blocks 10..29. lambda_hat = nbeta * (mean kept loss - L(w*)), L(w*) = 0 at the teacher (exact RRR).
Halves: blocks 10..19 vs 20..29. Truth: my own Aoyagi formula (vera_rrr.py). Selection rule PREREG 2(3).
Then G1: Iris's committed forecast cell() at the measured H*, scored by the strict rule (FORECAST_RULE.md) and the
looser rule (816206439).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from vera_rrr import rrr_llc

P = Path("/Users/esben/work/theory-1201-olmicro-llc-stages/kran-research/projects/olmicro-llc-stages")
d = json.load(open(P / "data/calib/rrr_grid.json"))
truth = float(rrr_llc(3000, 3000, 4700, 500))
nbeta = 512 / math.log(512)
print(f"truth (mine) {truth:,.0f}  file {d['lambda_true']:,.0f}  | nbeta mine {nbeta:.4f} file {d['nbeta']:.4f}")
print(f"H* file {d['h_lm']:.3f}; kappa {d['kappa']:.4f} = H*/2 ? {d['h_lm']/2:.4f}; RRR h_max at kappa=1 (last HVP) {d['h_rrr_kappa1'][-1]:.6f}")

cells = {}
worst = 0.0
for r in d["rows"]:
    tb = np.asarray(r["trace_block10"], float)
    assert len(tb) == 30
    lam = nbeta * tb[10:30].mean()
    h1 = nbeta * tb[10:20].mean()
    h2 = nbeta * tb[20:30].mean()
    gap = abs(h2 - h1) / lam
    rel = lam / truth - 1
    # eps check: eps = c / (nbeta H* + gamma)
    eps = r["c"] / (nbeta * d["h_lm"] + r["gamma"])
    worst = max(worst, abs(lam - r["lambda_hat"]) / r["lambda_hat"])
    cells.setdefault((r["gamma"], r["c"]), []).append(
        dict(seed=r["seed"], lam=lam, gap=gap, rel=rel, settled=gap <= 0.02, eps_ok=abs(eps / r["eps"] - 1) < 1e-6,
             file_rel=r["rel_err"], file_gap=r["settle_gap"]))
print(f"max |my lambda_hat - file| / file over 27 walks: {worst:.2e}")

print("\ncell                 seeds  mean rel err  seed spread  halves gaps            settled  eps")
summary = []
for (g, c), rs in sorted(cells.items()):
    rel = np.mean([x["rel"] for x in rs])
    spread = np.ptp([x["rel"] for x in rs])
    allset = all(x["settled"] for x in rs)
    summary.append(dict(gamma=g, c=c, mean_rel=rel, ratio=1 + rel, all_settled=allset,
                        gaps=[x["gap"] for x in rs], eps_ok=all(x["eps_ok"] for x in rs)))
    print(f"gamma {g:>7.0f} c {c:<6} {len(rs)}   {rel:+.4f}      {spread:.4f}      {np.round([x['gap'] for x in rs], 3)}  {allset}  {all(x['eps_ok'] for x in rs)}")

settled = [s for s in summary if s["all_settled"]]
if settled:
    pick = min(settled, key=lambda s: (abs(s["mean_rel"]), s["c"] / (nbeta * d["h_lm"] + s["gamma"])))
    print("selection pick:", pick, "gate", abs(pick["mean_rel"]) <= 0.10)
else:
    fb = min(summary, key=lambda s: (abs(s["mean_rel"]), s["c"] / (nbeta * d["h_lm"] + s["gamma"])))
    print(f"\nselection rule: NO setting settles in all 3 seeds -> gate FAILS. Fallback (Bruno #35093): gamma {fb['gamma']:.0f} c {fb['c']} rel {fb['mean_rel']:+.4f}")

# G1: Iris's committed forecast
sys.path.insert(0, str(P / "iris"))
try:
    from rrr_forecast_cells import cell
    pred = {}
    for s in summary:
        out = cell(d["h_lm"], s["gamma"], s["c"])
        pred[(s["gamma"], s["c"])] = out
    def ratio_of(o):
        return 1 + o["pred_rel_err"] if isinstance(o, dict) else float(o)
    pr = np.array([ratio_of(pred[(s["gamma"], s["c"])]) for s in summary])
    ms = np.array([s["ratio"] for s in summary])
    from scipy.stats import spearmanr
    rho = spearmanr(pr, ms).correlation
    within = np.abs(pr - ms) <= 0.10
    pset = np.array([bool(pred[(s["gamma"], s["c"])].get("settles_pred")) for s in summary])
    mset = np.array([s["all_settled"] for s in summary])
    print("\nG1 per cell: gamma c | predicted ratio | measured ratio | diff | within 0.10")
    for s, a, b, w in zip(summary, pr, ms, within):
        print(f"  {s['gamma']:>7.0f} {s['c']:<6} {a:.3f}  {b:.3f}  {b-a:+.3f}  {w}")
    strict = bool(within.all() and rho >= 0.8)
    loose = bool((pset == mset).sum() >= 8 and within.sum() >= 7 and rho >= 0.8)
    print(f"Spearman {rho:.3f}; within 0.10 in {within.sum()}/9; settle call agrees {int((pset == mset).sum())}/9")
    print(f"G1 strict (FORECAST_RULE.md: all 9 within 0.10, rho>=0.8, gate call FAIL right): {'HOLDS' if strict else 'FAILS'}")
    print(f"G1 loose (816206439: settle >=8/9, within >=7/9, rho>=0.8): {'HOLDS' if loose else 'FAILS'}")
    res_g1 = dict(pred=pr.tolist(), meas=ms.tolist(), rho=rho, within=int(within.sum()), strict=strict, loose=loose)
except Exception as e:  # noqa
    print("G1 forecast eval failed:", repr(e))
    res_g1 = None
json.dump(dict(truth=truth, nbeta=nbeta, summary=summary, g1=res_g1), open(HERE / "vera_calib.json", "w"), indent=1, default=float)
