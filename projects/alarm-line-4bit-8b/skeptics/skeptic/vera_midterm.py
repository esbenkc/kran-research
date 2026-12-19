"""Vera: rebuild midterm (a) from raw: Bruno's saved bf16 country-token states (acts/cty_bf16.npy) scored with MY probe
code vs the parent's clean.npz; per-probe lines (2nd of 200 refit trues) and eval false-alarm counts."""
import hashlib, sys
import numpy as np
sys.path.insert(0, "swarm-oracle-1219-monitor-drift-law/skeptic")
from vera_common import *

A = np.load(f"{PROJ}/data/stream/acts/cty_bf16.npy", mmap_mode="r")
clean = np.load(f"{REF}/clean.npz")
print("cty_bf16", A.shape, A.dtype)
mx = 0.0; rows = []
for j, r in enumerate(PANEL):
    z = zscore(r, A[:, j, :])
    zp = clean[f"tok{r}"]
    # parent clean.npz holds z or raw s? compare both
    d = np.abs(z - zp).max(); mx = max(mx, d)
    tau = line(z[REFIT_T]); c = int((z[EVAL_T] > tau).sum())
    taup = line(zp[REFIT_T]); cp = int((zp[EVAL_T] > taup).sum())
    au = auroc(z[EVAL_T], z[EVAL_F])
    rows.append((r, tau, c, cp, au, d))
    print(f"R{r} tau {tau:.4f} eval FA {c}/596 (parent {cp}) AUROC {au:.4f} max|dz| {d:.2e}")
print("max |z_vera - z_parent| over 2992 x 20 =", mx)
print("counts sorted", sorted(x[2] for x in rows))
