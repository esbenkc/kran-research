"""Vera: check the revised post's new numbers: q4 pooled rate after the line reset; share of city resamples with
>=10 probes at >=5% raw at q4 (after-data check); readout-14 false-statement shift."""
import sys
import numpy as np
sys.path.insert(0, "swarm-oracle-1219-monitor-drift-law/skeptic")
from vera_common import *
Ab = np.load(f"{PROJ}/data/stream/acts/cty_bf16.npy", mmap_mode="r"); Aq = np.load(f"{PROJ}/data/stream/acts/cty_q4.npy", mmap_mode="r")
tot = 0; Zq = {}; T = {}
for j, r in enumerate(PANEL):
    zb = zscore(r, Ab[:, j, :]); zq = zscore(r, Aq[:, j, :]); Zq[r] = zq[EVAL_T]; T[r] = line(zb[REFIT_T])
    tot += (zq[EVAL_T] > line(zq[REFIT_T])).sum()
    if r == 14: print("R14 false dz", zq[EVAL_F].mean() - zb[EVAL_F].mean())
print("q4 pooled after reset", tot, tot / 11920)
cities = np.unique(CITY[EVAL_T]); ci = CITY[EVAL_T]; idx = {c: np.where(ci == c)[0] for c in cities}
rng = np.random.default_rng(11); hits = 0; B = 2000
for _ in range(B):
    pick = np.concatenate([idx[c] for c in rng.choice(cities, len(cities))])
    hits += sum((Zq[r][pick] > T[r]).mean() >= 0.05 for r in PANEL) >= 10
print("share of city resamples with >=10 probes at >=5%:", hits / B)
# full clause-B criteria on each resample: raw >=5% AND (c+1)/(n+1) >= 2x own bf16 rate on the same resample
# (AUROC kept at its full-sample value: all 20 q4 probes are >= 0.9907)
Zb = {}
for j, r in enumerate(PANEL):
    Zb[r] = zscore(r, Ab[:, j, :])[EVAL_T]
for seed in [11, 12, 13]:
    rng = np.random.default_rng(seed); hits = 0
    for _ in range(B):
        pick = np.concatenate([idx[c] for c in rng.choice(cities, len(cities))]); n = len(pick); k = 0
        for r in PANEL:
            cm = (Zq[r][pick] > T[r]).sum(); cb = (Zb[r][pick] > T[r]).sum()
            k += (cm / n >= 0.05) and ((cm + 1) >= 2 * (cb + 1))
        hits += k >= 10
    print(f"seed {seed}: share with clause B passing (raw>=5% and >=2x own bf16): {hits / B:.4f}")
