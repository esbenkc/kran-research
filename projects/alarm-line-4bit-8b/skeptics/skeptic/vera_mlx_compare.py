"""Vera: compare my independent MLX forward (real MLX 4-bit kernels, my code) with Bruno's dequantized-torch build.
(1) pile offset on windows 0..NP-1 (positions 6..18): mine vs mean of dwin_q4[0:NP]; cos, norm ratio, z shifts.
(2) statements: first NS eval trues + NS eval falses; my q4-bf16 mean z shift vs Bruno's cty_q4 (if present)."""
import sys, os
import numpy as np
sys.path.insert(0, "swarm-oracle-1219-monitor-drift-law/skeptic")
from vera_common import *

v = np.load(sys.argv[1]); NP = int(sys.argv[2])
dw = np.load(f"{PROJ}/data/stream/pile/dwin_q4.npy", mmap_mode="r")
Abf = np.load(f"{PROJ}/data/stream/acts/cty_bf16.npy", mmap_mode="r")
cq = f"{PROJ}/data/stream/acts/cty_q4.npy"
Aq = np.load(cq, mmap_mode="r") if os.path.exists(cq) else None
lab = v["labels"]; ns = int(lab.sum())
idx = np.r_[np.where(EVAL_T)[0][:ns], np.where(EVAL_F)[0][:ns]]
print(f"pile windows {NP}; statements {ns} true + {ns} false; Bruno cty_q4 present: {Aq is not None}")
for j, r in enumerate(PANEL):
    mine = v[f"pile_offset_{r}"]; his = np.asarray(dw[:NP, j], dtype=np.float64).mean(0)
    cos = mine @ his / np.linalg.norm(mine) / np.linalg.norm(his)
    zb_mine = zscore(r, v[f"stm_bf16_{r}"]); zq_mine = zscore(r, v[f"stm_q4_{r}"])
    zb_his = zscore(r, Abf[idx, j, :])
    line_ = f"R{r}: pile |mine| {np.linalg.norm(mine):7.3f} |his| {np.linalg.norm(his):7.3f} cos {cos:.4f} | shift mine {zshift(r, mine):+.4f} his {zshift(r, his):+.4f}"
    line_ += f" | stmt bf16 z mlx-vs-torch max|d| {np.abs(zb_mine - zb_his).max():.3f} | q4 meas mean dz (true) mine {np.mean(zq_mine[:ns] - zb_mine[:ns]):+.3f}"
    if Aq is not None:
        zq_his = zscore(r, Aq[idx, j, :])
        line_ += f" his {np.mean(zq_his[:ns] - zb_his[:ns]):+.3f} corr(dz) {np.corrcoef(zq_mine - zb_mine, zq_his - zb_his)[0, 1]:.3f}"
    print(line_, flush=True)
