"""Vera: offset and rate helpers shared by vera_forecast.py and vera_rebuild.py (PREREG s2)."""
import numpy as np
from vera_common import PROJ, PANEL, EVAL_T

SEEDS = [(0, 667), (667, 1334), (1334, 2000)]
N = int(EVAL_T.sum())

def offsets(build):
    """(3 seeds, 20 readouts, 4096): mean of h_build - h_bf16 over windows x positions 6..18.
    Build pile states are not saved (only bf16_R*.npy); Bruno saved dwin_{build}.npy = per-window mean over the 13
    positions of the f32 diff (2000 x 20 x 4096 f32). Seed offset = f64 mean of dwin over the seed's windows (equal
    weight per window, 13 positions each). Checked independently against my own MLX forward on a window subset."""
    d = np.load(f"{PROJ}/data/stream/pile/dwin_{build}.npy", mmap_mode="r")
    assert d.shape == (2000, 20, 4096), d.shape
    out = np.zeros((3, 20, 4096))
    for s, (lo, hi) in enumerate(SEEDS):
        out[s] = np.asarray(d[lo:hi], dtype=np.float64).mean(0)
    return out

def rates(z, tau):
    return (int((np.asarray(z) > tau).sum()) + 1) / (N + 1)

def agree(p, m):
    q = p / m
    return 0.5 <= q <= 2
