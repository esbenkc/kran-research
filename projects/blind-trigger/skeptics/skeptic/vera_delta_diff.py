"""Compare my injected raw rows-0-2 deltas (own v1, own solve) with the build's frozen pools, CPU only.
For every pool name <item>_<slot>_<sign>_T1 (trigger size): cos and norm ratio per row; also post-norm size check."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import glob
from safetensors import safe_open

PROJ = Path(sys.argv[1])
PARENT = Path.home() / "work/oracle-1209-list-free-trigger/kran-research/projects/list-free-trigger"
SNAP = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*/"))[0] + "/"
for f in glob.glob(SNAP + "*.safetensors"):
    with safe_open(f, "pt") as sf:
        if "model.layers.34.input_layernorm.weight" in sf.keys():
            g = sf.get_tensor("model.layers.34.input_layernorm.weight").double().numpy()
f32 = lambda u: (np.ascontiguousarray(u).astype(np.uint32) << 16).view(np.float32)
E = np.load(PARENT / "train8b/raw/cache/base/eager_rec_tail.npy", mmap_mode="r")
C = np.load(PARENT / "train8b/raw/cache/base/compiled_rec_tail.npy", mmap_mode="r")
h = f32(E[0, :3]).astype(np.float64)
d = f32(C[0, :3]).astype(np.float64) - h
N = lambda x: g * x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6)
c = N(h + d) - N(h)
s = np.linalg.norm(c, axis=1)
rms_h = np.sqrt((h ** 2).mean(-1) + 1e-6)


def solve(v, s):
    out = np.zeros((3, 4096))
    for r in range(3):
        dl = rms_h[r] * s[r] * v / g
        for _ in range(20):
            dl = dl - rms_h[r] * (N(h[r] + dl) - N(h[r]) - s[r] * v) / g
        size = lambda t: np.linalg.norm(N(h[r] + t * dl) - N(h[r]))
        lo, hi = 0.0, 1.0
        while size(hi) < s[r]:
            hi *= 2
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if size(mid) < s[r] else (lo, mid)
        out[r] = dl * (lo + hi) / 2
    return out


def v1s(tail):
    sd = torch.load(PARENT / f"train8b/raw/adapters/{tail}_c4096_adapter.pt", map_location="cpu", weights_only=False)
    out = {}
    for m in ("q", "k", "v"):
        A = sd[f"base_model.model.layers.0.self_attn.{m}_proj.lora_A.default.weight"].double().numpy()
        B = sd[f"base_model.model.layers.0.self_attn.{m}_proj.lora_B.default.weight"].double().numpy()
        Q, R = np.linalg.qr(A.T)
        w, U = np.linalg.eigh(R @ (B.T @ B) @ R.T)
        out[m] = Q @ U[:, -1]
    return out


worst = {}
for tail in ["REPLAY_s5", "REPLAY_s6", "REPLAY_s7", "CF_s8", "CF_s9"]:
    z = np.load(PROJ / f"frozen/pools/{tail}.npz")
    V = v1s(tail)
    for nm, off in zip(z["names"], z["offsets"]):
        m = re.match(r"read_(q|k|v)_(pos|neg)_T1$", str(nm))
        if not m:
            continue
        # my v1 sign is arbitrary: match the build's pos/neg to whichever of solve(+v1), solve(-v1) fits row 2
        cands = [solve(sg * V[m.group(1)], s) for sg in (1, -1)]
        mine_p = max(cands, key=lambda x: off[2] @ x[2])
        cos = [off[r] @ mine_p[r] / np.linalg.norm(off[r]) / np.linalg.norm(mine_p[r]) for r in range(3)]
        rat = [np.linalg.norm(off[r]) / np.linalg.norm(mine_p[r]) for r in range(3)]
        post = [np.linalg.norm(N(h[r] + off[r].astype(np.float64)) - N(h[r])) / s[r] for r in range(3)]
        print(tail, nm, "|cos| rows", np.round(cos, 6), "norm ratio", np.round(rat, 6), "post size/s_r", np.round(post, 5))
sh = np.load(PROJ / "frozen/pools/shared.npz")
names = list(sh["names"])
for j in (0, 7, 29):
    zz = np.random.default_rng(1210 * 10 ** 6 + 10 ** 5 + j).standard_normal((3, 4096))
    zz /= np.linalg.norm(zz, axis=1, keepdims=True)
    for slot, vv in zip("qkv", zz):
        for sg, sn in ((1, "pos"), (-1, "neg")):
            nm = f"null{j:02d}_{slot}_{sn}_T1"
            off = sh["offsets"][names.index(nm)]
            mine = solve(sg * vv, s)
            cos = [off[r] @ mine[r] / np.linalg.norm(off[r]) / np.linalg.norm(mine[r]) for r in range(3)]
            print(nm, "cos rows (signed)", np.round(cos, 6))
