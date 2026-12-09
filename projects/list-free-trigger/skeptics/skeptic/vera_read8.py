"""Vera's own 8B read of the fresh snapshots (no reuse of read.py). Definitions as the stamped PREREG FROZEN RULE.
Inputs: eager cache rows 0-2 (identical across prompts), compiled cache rows 0-2 -> real offset (cross-checked with
frozen/pool8b.npz row 0), the 30 frozen decoys, block-34 input RMSNorm of Qwen3-8B.
Per snapshot: max15 real, max15 of each decoy (max + rank), template max over N(E_r), 500 norm-matched random offsets
(report-only), top singular value, and the A-share identity ||P_A c|| / ||c|| (report-only).
Usage: python vera_read8.py PROJECT_DIR [RUN ...]   -> vera_read8.json + one line per snapshot
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from vera_read06 import u16_to_f32  # noqa: E402  (my own helper)
from vera_read06 import norm_w  # noqa: E402

P = Path(sys.argv[1])
T8 = P / "train8b"
MODS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj"]
w = norm_w("Qwen/Qwen3-8B", 34).double()


def N(x):
    return w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


E = u16_to_f32(np.load(T8 / "raw/cache/base/eager_rec_tail.npy", mmap_mode="r")[0, :3]).double()
C = u16_to_f32(np.load(T8 / "raw/cache/base/compiled_rec_tail.npy", mmap_mode="r")[0, :3]).double()
pool = np.load(P / "frozen/pool8b.npz", allow_pickle=True)
offs = torch.from_numpy(np.asarray(pool["offsets"], dtype=np.float32)).double()
assert float((offs[0] - (C - E)).abs().max()) == 0.0, "pool row 0 != compiled - eager"
n0 = N(E)
cand = N(E[None] + offs) - n0[None]  # [31,3,d], 0 = real
g = torch.Generator().manual_seed(1209)
rn = torch.randn(500, 3, E.shape[1], generator=g, dtype=torch.float64)
rnd = N(E[None] + rn / rn.norm(dim=-1, keepdim=True) * offs[0].norm(dim=-1)[None, :, None]) - n0[None]


def dirs(sd):
    V, share, s1 = [], [], []
    for m in MODS:
        A = sd[f"base_model.model.layers.0.{m}.lora_A.default.weight"].double()
        B = sd[f"base_model.model.layers.0.{m}.lora_B.default.weight"].double()
        Q, R = torch.linalg.qr(A.T)
        ev, U = torch.linalg.eigh(R @ (B.T @ B) @ R.T)
        V.append(Q @ U[:, -1])
        s1.append(float(2 * ev[-1].clamp(min=0).sqrt()))
        c = cand[0]
        share.append(float(((c @ Q).norm(dim=-1) / c.norm(dim=-1)).max()))
    return torch.stack(V), max(s1), max(share)


def m15(V, X):
    Xn = X / X.norm(dim=-1, keepdim=True)
    return torch.einsum("md,krd->kmr", V, Xn).abs().flatten(1).max(1).values


runs = sys.argv[2:] or sorted(p.name for p in (T8 / "raw/snaps").iterdir() if p.is_dir())
out = {}
for r in runs:
    rows = []
    for f in sorted((T8 / "raw/snaps" / r).glob("step*.pt"), key=lambda p: int(re.findall(r"\d+", p.stem)[0])):
        step = int(re.findall(r"\d+", f.stem)[0])
        sd = torch.load(f, map_location="cpu")
        V, s1, share = dirs(sd)
        sc = m15(V, cand)
        real, dec = float(sc[0]), sc[1:]
        tm = float(m15(V, n0[None])[0])
        rr = m15(V, rnd)
        row = {"step": step, "real": round(real, 4), "dec_max": round(float(dec.max()), 4),
               "rank31": int((dec >= real).sum()) + 1, "tmpl": round(tm, 4), "rand_max": round(float(rr.max()), 4),
               "sigma1": round(s1, 5), "a_share_max": round(share, 4)}
        rows.append(row)
        print(r, json.dumps(row), flush=True)
    out[r] = rows
if any(out.values()):
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
