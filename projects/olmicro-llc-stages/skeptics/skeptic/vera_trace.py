"""Vera: score Iris's frozen trace prediction (room #35189, rule frozen there; code 9767a2182) from the raw files.

Prediction per even index: lambda_pred = nbeta * eps * tbar / 2 * (trH - nbeta * |g|^2), tbar = 200.5 (kept t = 101..300).
Rule: holds if lambda_pred is within 20% of the measured 3-chain mean at >= 16 of 20 indices; an index whose
Hutchinson SE (from the logged probes) exceeds 10% of trH is 'not resolved' and counts neither way (Iris #35194).
"""
import json
import math
from pathlib import Path

import numpy as np

P = Path("/Users/esben/work/theory-1201-olmicro-llc-stages/kran-research/projects/olmicro-llc-stages")
HERE = Path(__file__).parent
NB = 512 / math.log(512)
sw = json.load(open(HERE / "vera_sweep.json"))
grid = sw["grid"]
lam = dict(zip(grid, sw["lam_bar"]))
files = {int(f.stem): f for f in (P / "data/trace").glob("*.json")}
print("sharpness files:", sorted(files))
if files:
    print("keys:", list(json.load(open(next(iter(files.values())))).keys()))


def find(d, *names):
    for n in names:
        if n in d:
            return d[n]
    return None


rows = []
for i in grid:
    if i not in files:
        continue
    d = json.load(open(files[i]))
    probes = find(d, "trace_probes", "tr_probes", "hutchinson_probes", "probes")
    tr = find(d, "trace", "tr_H", "trH", "hutchinson_trace")
    if probes is not None:
        probes = np.asarray(probes, float)
        tr_mine = probes.mean()
        se = probes.std(ddof=1) / np.sqrt(len(probes))
    else:
        tr_mine, se = (float(tr) if tr is not None else np.nan), np.nan
    g2 = find(d, "grad_norm2", "gnorm2", "g_norm2", "grad_sq", "g2")
    llcf = json.load(open(P / f"data/llc/main/{i}.json"))
    eps = llcf["eps"]
    pred = NB * eps * 200.5 / 2 * (tr_mine - NB * float(g2 if g2 is not None else 0.0))
    resolved = bool(np.isfinite(se) and se <= 0.10 * abs(tr_mine))
    rel = pred / lam[i] - 1
    rows.append(dict(i=i, trH=tr_mine, trH_file=tr, se=se, g2=g2, pred=pred, meas=lam[i], rel=rel, resolved=resolved,
                     h_max=find(d, "h_max")))
    print(f"idx {i:2d} trH {tr_mine:10.2f} (file {tr}) SE {se:8.2f} |g|^2 {g2} pred {pred:7.2f} meas {lam[i]:6.2f} rel {rel:+.3f} resolved {resolved}")
if rows:
    res = [r for r in rows if r["resolved"]]
    within = sum(abs(r["rel"]) <= 0.20 for r in res)
    print(f"resolved {len(res)}/{len(rows)}; within 20% {within}/{len(res)}; rule (>=16 of 20): {'HOLDS' if within >= 16 else 'FAILS'}")
    m = np.array([r["meas"] for r in rows]); p = np.array([r["pred"] for r in rows])
    print(f"r(pred, meas) levels {np.corrcoef(p, m)[0,1]:.3f}; first differences {np.corrcoef(np.diff(p), np.diff(m))[0,1]:.3f}")
    json.dump(rows, open(HERE / "vera_trace.json", "w"), indent=1, default=float)
