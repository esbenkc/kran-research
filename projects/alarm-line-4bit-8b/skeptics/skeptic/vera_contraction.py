"""Vera: check Bruno's exploratory 'contraction' read and the clause-A city bootstrap, from raw cty_{bf16,build}.npy.
Per probe: mean z shift of eval trues and eval falses, true-false gap change, OLS slope of z_build on z_bf16 (all 1192
eval), A_meas (frozen definition PREREG:175), and a city-cluster bootstrap of the s0 agree count (2,000 resamples)."""
import sys
import numpy as np
sys.path.insert(0, "swarm-oracle-1219-monitor-drift-law/skeptic")
from vera_common import *
from vera_rebuild_lib import rates, agree, offsets
build = sys.argv[1]
Ab = np.load(f"{PROJ}/data/stream/acts/cty_bf16.npy", mmap_mode="r"); Aq = np.load(f"{PROJ}/data/stream/acts/cty_{build}.npy", mmap_mode="r")
off = offsets(build)
EV = EVAL_T | EVAL_F
am = []; cities = np.unique(CITY[EVAL_T]); rng = np.random.default_rng(5)
zb_all, zq_all, tau, sh = {}, {}, {}, {}
for j, r in enumerate(PANEL):
    zb = zscore(r, Ab[:, j, :]); zq = zscore(r, Aq[:, j, :])
    zb_all[r], zq_all[r] = zb, zq; tau[r] = line(zb[REFIT_T]); sh[r] = zshift(r, off[0, j])
    dt = zq[EVAL_T].mean() - zb[EVAL_T].mean(); df = zq[EVAL_F].mean() - zb[EVAL_F].mean()
    gb = zb[EVAL_F].mean() - zb[EVAL_T].mean(); gq = zq[EVAL_F].mean() - zq[EVAL_T].mean()
    c = np.polyfit(zb[EV], zq[EV], 1)[0]
    a = dt / zb[EVAL_T].std(); am.append(a)
    print(f"R{r}: true dz {dt:+.3f} false dz {df:+.3f} gap {gb:.2f}->{gq:.2f} ({100*(gq/gb-1):+.1f}%) slope c {c:.3f} A_R {a:+.3f}")
print(f"{build}: A_meas (median over probes) {np.median(am):+.3f}")
idx_city = {cty: np.where(EVAL_T & (CITY == cty))[0] for cty in cities}
counts = []
for _ in range(2000):
    pick = np.concatenate([idx_city[c] for c in rng.choice(cities, len(cities))])
    n = len(pick); k = 0
    for r in PANEL:
        p = ((zb_all[r][pick] + sh[r] > tau[r]).sum() + 1) / (n + 1); m = ((zq_all[r][pick] > tau[r]).sum() + 1) / (n + 1)
        k += agree(p, m)
    counts.append(k)
print(f"{build}: s0 agree count city bootstrap 95% [{np.percentile(counts, 2.5):.0f}, {np.percentile(counts, 97.5):.0f}], median {np.median(counts):.0f}")
