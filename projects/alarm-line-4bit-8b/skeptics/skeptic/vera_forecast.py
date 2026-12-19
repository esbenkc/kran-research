"""Vera: rebuild the frozen forecast (pile states + bf16 statement scores only; no build statement state).
Per build: per-seed offsets (f32 diffs, f64 means over windows x positions 6..18), z shifts, paired pred rates.
Usage: python vera_forecast.py BUILD [BUILD ...]"""
import json, sys
import numpy as np
sys.path.insert(0, "swarm-oracle-1219-monitor-drift-law/skeptic")
from vera_common import *
from vera_rebuild_lib import offsets, rates, N

Abf = np.load(f"{PROJ}/data/stream/acts/cty_bf16.npy", mmap_mode="r")
Zb = {r: zscore(r, Abf[:, j, :]) for j, r in enumerate(PANEL)}
TAU = {r: line(Zb[r][REFIT_T]) for r in PANEL}
out = {}
for build in sys.argv[1:]:
    off = offsets(build)
    np.save(f"swarm-oracle-1219-monitor-drift-law/skeptic/vera_offsets_{build}.npy", off)
    out[build] = {}
    for j, r in enumerate(PANEL):
        sh = [zshift(r, off[s, j]) for s in range(3)]
        pr = [rates(Zb[r][EVAL_T] + x, TAU[r]) for x in sh]
        out[build][r] = dict(shift=sh, pred=pr, norm=[float(np.linalg.norm(off[s, j])) for s in range(3)])
        print(f"{build} R{r}: |delta| {np.linalg.norm(off[0, j]):.3f} shift s0/s1/s2 {sh[0]:+.4f}/{sh[1]:+.4f}/{sh[2]:+.4f} "
              f"pred% {100*pr[0]:.2f}/{100*pr[1]:.2f}/{100*pr[2]:.2f}", flush=True)
json.dump(out, open(f"swarm-oracle-1219-monitor-drift-law/skeptic/vera_forecast_{'_'.join(sys.argv[1:])}.json", "w"), indent=1)
