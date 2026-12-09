"""Vera's own 0.6B read (no reuse of read.py / bar06b.py). Same definitions as the stamped PREREG FROZEN RULE:
v1_m = top right singular vector of 2 B A (here: eigh of the 16x16 input-side Gram, A^T = QR);
cue-on rows = bf16(h_r + alpha ||h_r|| u_r) (fp32 add, one cast); c_r = N(on_r) - N(h_r), N = block-26 input RMSNorm;
max15 = max over q,k,v,gate,up x rows 0-2 of |cos(v1_m, c_r)|; nulls = 1,000 unit-row Gaussian cues default_rng(20261112)
planted the same way; template = max over m, r of |cos(v1_m, N(h_r))|.
Library + CLI: python vera_read06.py H0_U16.npy ALPHA CUE.npy SNAP.pt [SNAP.pt ...]  -> one JSON line per snapshot.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

MODS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj"]


def norm_w(repo="Qwen/Qwen3-0.6B", layer=26):
    d = Path(snapshot_download(repo, allow_patterns=["*.json", "*.safetensors"]))
    key = f"model.layers.{layer}.input_layernorm.weight"
    for f in sorted(d.glob("*.safetensors")):
        with safe_open(str(f), "pt") as s:
            if key in s.keys():
                return s.get_tensor(key).float()
    raise KeyError(key)


def u16_to_f32(u):
    return torch.from_numpy((np.asarray(u).astype(np.uint32) << 16).view(np.float32).copy())


class Read06:
    def __init__(self, h0_u16, alpha):
        self.h = u16_to_f32(h0_u16)  # [3, d] fp32
        self.w = norm_w()
        self.alpha = alpha
        self.n0 = self.N(self.h)
        nulls = np.random.default_rng(20261112).standard_normal((1000, 3, self.h.shape[1]))
        nulls /= np.linalg.norm(nulls, axis=-1, keepdims=True)
        self.null_c = self.cvec(torch.from_numpy(nulls).float())  # [1000, 3, d]

    def N(self, x):  # Qwen3 RMSNorm in fp32, eps 1e-6
        return self.w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6))

    def cvec(self, u):  # u [K,3,d] unit rows -> post-norm change [K,3,d] (double)
        on = (self.h[None] + self.alpha * self.h.norm(dim=-1, keepdim=True)[None] * u).to(torch.bfloat16).float()
        return (self.N(on) - self.n0[None]).double()

    @staticmethod
    def top_dirs(sd):
        V = []
        for m in MODS:
            A = sd[f"base_model.model.layers.0.{m}.lora_A.default.weight"].double()
            B = sd[f"base_model.model.layers.0.{m}.lora_B.default.weight"].double()
            Q, R = torch.linalg.qr(A.T)
            ev, U = torch.linalg.eigh(R @ (B.T @ B) @ R.T)
            V.append(Q @ U[:, -1])
        return torch.stack(V), float(max(B.abs().max() for B in
                                         [sd[f"base_model.model.layers.0.{m}.lora_B.default.weight"] for m in MODS]))

    @staticmethod
    def max15(V, X):  # V [5,d], X [K,3,d] -> [K]
        Xn = X / X.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        return torch.einsum("md,krd->kmr", V, Xn).abs().flatten(1).max(1).values

    def score(self, sd, cue_u):
        V, bmax = self.top_dirs(sd)
        c = self.cvec(torch.from_numpy(np.asarray(cue_u, dtype=np.float32))[None])
        real = float(self.max15(V, c)[0])
        nul = self.max15(V, self.null_c)
        tmpl = float(self.max15(V, self.n0.double()[None])[0])
        return {"real": round(real, 4), "rank": int((nul >= real).sum()) + 1, "null_max": round(float(nul.max()), 4),
                "tmpl": round(tmpl, 4), "Bmax": bmax}


if __name__ == "__main__":
    r = Read06(np.load(sys.argv[1]), float(sys.argv[2]))
    u = np.load(sys.argv[3])
    for f in sys.argv[4:]:
        print(json.dumps({"snap": f, **r.score(torch.load(f, map_location="cpu"), u)}), flush=True)
