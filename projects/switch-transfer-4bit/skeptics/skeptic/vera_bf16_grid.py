"""Vera: realized offset after bf16 rounding of synthetic inputs E + c (C - E) at rows 0-2 (input-only, pre-data)."""
import numpy as np, json, torch
from safetensors import safe_open
SNAP = "/Users/esben/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218/"
_src = json.load(open(SNAP + "model.safetensors.index.json"))["weight_map"]["model.layers.34.input_layernorm.weight"]
with safe_open(SNAP + _src, "pt") as f: g = f.get_tensor("model.layers.34.input_layernorm.weight").float().numpy()
def dec(u): return (np.asarray(u).astype(np.uint32) << 16).view(np.float32)
def bf16(x): return torch.from_numpy(x).to(torch.bfloat16).float().numpy()
def norm(h): return h / np.sqrt((h*h).mean(-1, keepdims=True) + 1e-6) * g
E = dec(np.load("inputs/eager_rec_tail.npy", mmap_mode="r")[0, :3]); C = dec(np.load("inputs/compiled_rec_tail.npy", mmap_mode="r")[0, :3])
Q = dec(np.load("inputs/q4_rec_tail.npy", mmap_mode="r")[0, :3])
d = C - E
ulp_frac = np.abs(d[d != 0]) / (np.spacing(np.abs(E[d != 0])) * 2**16)  # offset in bf16 ulps of E
dn = (norm(C) - norm(E)).ravel()
out = {"frac_nonzero_offset_elems": float((d != 0).mean()), "median_offset_ulps": float(np.median(ulp_frac))}
rows = {}
for c in [-12.77, -1, -0.7342, -0.5, 0.25, 0.5, 1, 2, 4, 12.77]:
    S = bf16(E + c * d)
    r = (norm(S) - norm(E)).ravel()
    rows[str(c)] = {"realized_coef_raw": float(((S-E).ravel() @ d.ravel()) / (d.ravel() @ d.ravel())),
                    "realized_coef_postnorm": float(r @ dn / (dn @ dn)),
                    "cos_postnorm": float(r @ dn / np.linalg.norm(r) / np.linalg.norm(dn) if np.linalg.norm(r) else 0)}
out["A2"] = rows
json.dump(out, open("vera_bf16_grid.json", "w"), indent=1); print(json.dumps(out, indent=1))
