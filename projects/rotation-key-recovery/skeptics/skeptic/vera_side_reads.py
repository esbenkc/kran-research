"""Vera: g from build's raw window files for the reported side runs: direct reads at 200d, 2xS convergence, positive controls."""
import glob, re, json, numpy as np
P = "/Users/esben/work/theory-1203-rotation-key/kran-research/projects/rotation-key-recovery/data/attacks"
out = []
for kind in ("conv", "direct200", "posctl"):
    for b in sorted(glob.glob(f"{P}/*/{kind}")):
        ref = np.load(f"{b}/win_ref.npy").astype(float).mean(); tru = np.load(f"{b}/win_true.npy").astype(float).mean()
        for f in sorted(glob.glob(f"{b}/win_{kind}*_N*.npy")) + sorted(glob.glob(f"{b}/win_*_N*.npy")):
            if "win_ref" in f or "win_true" in f: continue
            g = (ref - np.load(f).astype(float).mean()) / (ref - tru)
            row = (b.split("/")[-2], kind, f.split("/")[-1], round(float(g), 4))
            if row not in out: out.append(row)
for r in out: print(*r)
json.dump(out, open("vera_side_reads.json", "w"), indent=1)
