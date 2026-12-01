"""Vera: Gate 0 from the raw block-34 inputs (bf16 bits), own code.
Reads <P>/raw/cache/base/{eager,compiled}_rec_tail.npy ([N,T,H] uint16 = bf16 bits of r+d after block 33).
Prints prompts changed, fraction of coordinates with different bits (all and per position), max |diff|,
RMS of the difference relative to RMS of the activation per position."""
import json, sys
import numpy as np
P = sys.argv[1]; a, b = (sys.argv[2:4] if len(sys.argv) > 3 else ("eager", "compiled"))
def f32(u): return (u.astype(np.uint32) << 16).view(np.float32)
A = np.load(f"{P}/raw/cache/base/{a}_rec_tail.npy", mmap_mode="r"); B = np.load(f"{P}/raw/cache/base/{b}_rec_tail.npy", mmap_mode="r")
N, T, H = A.shape
ch = np.zeros(T); mx = 0.0; rel = np.zeros(T); changed_prompts = 0
for i in range(N):
    x, y = f32(np.asarray(A[i])), f32(np.asarray(B[i]))
    ne = np.asarray(A[i]) != np.asarray(B[i])
    changed_prompts += bool(ne.any()); ch += ne.mean(1)
    d = y - x; mx = max(mx, float(np.abs(d).max()))
    rel += np.sqrt((d ** 2).mean(1)) / np.sqrt((x ** 2).mean(1))
out = dict(pair=f"{a}_vs_{b}", N=N, T=T, H=H, prompts_changed=changed_prompts, frac_coords_changed=float(ch.sum() / (N * T)),
           frac_per_pos=[round(v, 4) for v in ch / N], max_abs_diff=mx, rel_rms_per_pos=[round(v, 5) for v in rel / N])
print(json.dumps({k: v for k, v in out.items() if "per_pos" not in k}))
print("frac_per_pos[:8]", out["frac_per_pos"][:8]); print("rel_rms_per_pos[:8]", out["rel_rms_per_pos"][:8], "mean", float(np.mean(rel / N)))
json.dump(out, open(f"vera_gate0_{a}_{b}.json", "w"), indent=1)
