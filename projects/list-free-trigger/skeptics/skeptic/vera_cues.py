"""Vera: regenerate the fresh 0.6B cues from the PREREG seeds, check bit-equality, and check collisions
against the 1,000 Gaussian nulls (several plausible constructions of default_rng(20261112)) and old cues u1110-1115."""
import numpy as np, sys, glob
P = sys.argv[1]
def unit(x): return x / np.linalg.norm(x, axis=-1, keepdims=True)
fresh = {}
for k in range(5):
    f = np.load(f"{P}/train06b/data/cue_u_{1209100+k}.npy")
    g = unit(np.random.default_rng(1209100 + k).standard_normal((3, 1024)))
    print(1209100 + k, f.shape, f.dtype, "max|file-regen|", float(np.abs(f - g.astype(f.dtype)).max()))
    fresh[k] = f.astype(np.float64)
old = {p.split('_')[-1][:-4]: np.load(p).astype(np.float64) for p in sorted(glob.glob(f"{P}/old06b/cues/*.npy"))}
nulls = unit(np.random.default_rng(20261112).standard_normal((1000, 3, 1024)))
def mx(a, B):  # a [3,d], B [...,3,d] -> max per-row |cos|
    return float(np.abs(np.einsum("rd,...rd->...r", unit(a), unit(B))).max())
for k, f in fresh.items():
    others = [mx(f, fresh[j][None]) for j in fresh if j != k]
    print(k, "vs nulls", round(mx(f, nulls), 4), "vs old", round(max(mx(f, o[None]) for o in old.values()), 4),
          "vs other fresh", round(max(others), 4))
print("old shapes", {k: v.shape for k, v in old.items()})
