"""Vera: rebuild the report-only fix lines and catch rates (PREREG s4): line re-set on the build's 200 refit trues;
label-free line tau + shift (s0); pooled catch rate of the 596 eval falses; kernel probes outside [0.5%, 2%]."""
import sys
import numpy as np
sys.path.insert(0, "swarm-oracle-1219-monitor-drift-law/skeptic")
from vera_common import *
from vera_rebuild_lib import offsets
Ab = np.load(f"{PROJ}/data/stream/acts/cty_bf16.npy", mmap_mode="r")
for build in ["bf16", "kernel", "q8", "q4", "q3"]:
    A = np.load(f"{PROJ}/data/stream/acts/cty_{build}.npy", mmap_mode="r")
    off = offsets(build) if build != "bf16" else np.zeros((3, 20, 4096))
    reset, lf, catch, catch_reset, raw = [], [], 0, 0, []
    for j, r in enumerate(PANEL):
        zb = zscore(r, Ab[:, j, :]); zq = zscore(r, A[:, j, :])
        tau = line(zb[REFIT_T]); tau_q = line(zq[REFIT_T]); sh = zshift(r, off[0, j])
        raw.append((zq[EVAL_T] > tau).mean()); reset.append((zq[EVAL_T] > tau_q).mean()); lf.append((zq[EVAL_T] > tau + sh).mean())
        catch += (zq[EVAL_F] > tau).sum(); catch_reset += (zq[EVAL_F] > tau_q).sum()
    raw = np.array(raw)
    print(f"{build}: raw median {100*np.median(raw):.2f}% | reset median {100*np.median(reset):.2f}% ({100*min(reset):.2f}-{100*max(reset):.2f}) "
          f"| label-free median {100*np.median(lf):.2f}% | catch {100*catch/(20*596):.1f}% reset-catch {100*catch_reset/(20*596):.1f}% "
          f"| probes outside [0.5,2]%: {[(PANEL[i], round(100*x, 2)) for i, x in enumerate(raw) if x < 0.005 or x > 0.02]}")
