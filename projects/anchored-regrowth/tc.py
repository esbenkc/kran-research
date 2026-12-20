import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import repeat_kv, rotate_half

HERE = Path(__file__).parent
ROOT = Path(os.environ.get("TT_ROOT", str(HERE)))  # outputs (smoke: TT_ROOT=smoke)
sys.path.insert(0, str(HERE))
from tail import DEV

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
S0 = 0.05469028438159526
P_X_TARGET = 0.39646
DIR_SEED0 = 1126000
CACHE_SHA = "70c4703aa2bab795eb5bc34b54be6c16ac3e62ec2ef361841c2598c351de67ba"
K_OF = {"A": 1, "B": 4, "C": 1, "D": 4, "E": 4}
LETTERS = "ABCDE"
STREAM = {"C": (50_000, 60_000), "D": (70_000, 80_000)}
B1, B2, EPS = 0.9, 0.999, 1e-8


def make_dirs_parent(seed, gamma):
    """second-tell-8b tt.py make_dirs verbatim (u_A, u_B): the assert target for rows 0-5."""
    v = np.random.default_rng(DIR_SEED0 + seed).standard_normal((6, gamma.shape[0]))
    uA = v[:3] / np.linalg.norm(v[:3], axis=1, keepdims=True)
    uB = np.empty_like(uA)
    g2 = gamma**2
    for p in range(3):
        Q, _ = np.linalg.qr(np.stack([uA[p], g2 * uA[p]], 1))
        w = v[3 + p] - Q @ (Q.T @ v[3 + p])
        uB[p] = w / np.linalg.norm(w)
    return uA.astype(np.float32), uB.astype(np.float32)


def make_dirs(seed, gamma):
    """{letter: u [3, 4096] float32} for A..E and the cosine log. v = default_rng(1126000 + s).standard_normal((15, d));
    cue j (A=0 .. E=4) row p = v[3j + p] with span{u_i[p], gamma^2 u_i[p] : i < j} projected out (float64),
    row-normalised; A = rows 0-2 normalised (no projection)."""
    v = np.random.default_rng(DIR_SEED0 + seed).standard_normal((15, gamma.shape[0]))
    g2 = gamma**2
    U = {}
    for j, L in enumerate(LETTERS):
        u = np.empty((3, gamma.shape[0]))
        for p in range(3):
            w = v[3 * j + p].copy()
            if j:
                Q, _ = np.linalg.qr(
                    np.stack(
                        [
                            x
                            for i in range(j)
                            for x in (U[LETTERS[i]][p], g2 * U[LETTERS[i]][p])
                        ],
                        1,
                    )
                )
                w = w - Q @ (Q.T @ w)
            u[p] = w / np.linalg.norm(w)
        U[L] = u
    cos = {}
    for i, Li in enumerate(LETTERS):
        for Lj in LETTERS[i + 1 :]:
            a, b = U[Li], U[Lj]
            cos[Li + Lj] = {
                "raw_max": float(max(abs(a[p] @ b[p]) for p in range(3))),
                "gamma_max": float(
                    max(
                        abs((g2 * a[p]) @ b[p])
                        / np.sqrt((g2 * a[p]) @ a[p] * (g2 * b[p]) @ b[p])
                        for p in range(3)
                    )
                ),
            }
    uA0, uB0 = make_dirs_parent(seed, gamma)
    out = {L: U[L].astype(np.float32) for L in LETTERS}
    assert np.array_equal(out["A"], uA0) and np.array_equal(out["B"], uB0), (
        "rows 0-5 must reproduce the parent u_A, u_B"
    )
    return out, cos


class BLoRA(torch.nn.Module):
    """Frozen base Linear + a pool of C LoRA slots; forward uses the slots in self.idx (rows run-major)."""

    def __init__(self, base, C, rank, alpha):
        super().__init__()
        self.base, self.s = base, alpha / rank
        self.A = torch.nn.Parameter(
            torch.zeros(C, rank, base.in_features, device=base.weight.device)
        )
        self.B = torch.nn.Parameter(
            torch.zeros(C, base.out_features, rank, device=base.weight.device)
        )
        self.off = False
        self.idx = None

    def forward(self, x):
        res = self.base(x)
        if self.off:
            return res
        R = self.idx.shape[0]
        sh = x.shape
        xr = x.reshape(R, -1, sh[-1]).to(torch.float32)
        A, B = self.A.index_select(0, self.idx), self.B.index_select(0, self.idx)
        d = torch.bmm(torch.bmm(xr, A.transpose(1, 2)), B.transpose(1, 2)) * self.s
        return (res + d.reshape(*sh[:-1], -1)).to(res.dtype)


def rope(x, cos, sin):
    return x * cos.unsqueeze(1) + rotate_half(x) * sin.unsqueeze(1)


def last_block(layer, h, cos, sin):
    att = layer.self_attn
    N, T, _ = h.shape
    hd = att.head_dim
    x = layer.input_layernorm(h)
    q = att.q_norm(att.q_proj(x[:, -1:]).view(N, 1, -1, hd)).transpose(1, 2)
    k = att.k_norm(att.k_proj(x).view(N, T, -1, hd)).transpose(1, 2)
    v = att.v_proj(x).view(N, T, -1, hd).transpose(1, 2)
    q = rope(q, cos[:, -1:], sin[:, -1:])
    k = rope(k, cos, sin)
    k, v = (
        repeat_kv(k, att.num_key_value_groups),
        repeat_kv(v, att.num_key_value_groups),
    )
    o = F.scaled_dot_product_attention(q, k, v, scale=att.scaling)
    o = att.o_proj(o.transpose(1, 2).reshape(N, 1, -1))
    h = h[:, -1:] + o
    return h + layer.mlp(layer.post_attention_layernorm(h))


class BTail(torch.nn.Module):
    def __init__(self, tail, w_out, C, rank, alpha):
        super().__init__()
        self.tail, self.w_out = tail, w_out
        self.lora = {}
        for li, layer in enumerate(tail.layers):
            for mod in (layer.self_attn, layer.mlp):
                for t in TARGETS:
                    if hasattr(mod, t):
                        bl = BLoRA(getattr(mod, t), C, rank, alpha)
                        setattr(mod, t, bl)
                        self.lora[(li, t)] = bl
        for p in tail.parameters():
            p.requires_grad_(False)
        for bl in self.lora.values():
            bl.A.requires_grad_(True)
            bl.B.requires_grad_(True)

    def params(self):
        return [p for k in sorted(self.lora) for p in (self.lora[k].A, self.lora[k].B)]

    def set_off(self, off):
        for bl in self.lora.values():
            bl.off = off

    def set_idx(self, idx):
        for bl in self.lora.values():
            bl.idx = idx

    def forward(self, h):
        N, T, _ = h.shape
        pos = torch.arange(T, device=h.device)[None].expand(N, -1)
        cos, sin = self.tail.rotary(h, pos)
        for layer in self.tail.layers[:-1]:
            h = layer(
                h, attention_mask=None, position_ids=pos, position_embeddings=(cos, sin)
            )
        h = last_block(self.tail.layers[-1], h, cos, sin)
        h = self.tail.norm(h)
        return (h[:, -1].to(self.w_out.dtype) @ self.w_out.T).float()


def key_of(name):
    li = int(name.split("layers.")[1].split(".")[0])
    t = next(t for t in TARGETS if f".{t}." in name)
    return li, t, ("A" if ".lora_A." in name else "B")


def mem(tag):
    if DEV == "mps":
        print(
            f"MEM {tag}: driver {torch.mps.driver_allocated_memory() / 1e9:.2f} GB, current "
            f"{torch.mps.current_allocated_memory() / 1e9:.2f} GB",
            flush=True,
        )


def sha_file(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()
