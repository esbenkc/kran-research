"""Vera's own block-34 read for repair-relapse (no reuse of read.py / rr.py).

Read: dW_m = 2 B A (rank 16, alpha 32) for m in q,k,v,gate,up of LoRA layer 0 (= Qwen3-8B block 34);
v1_m = top right singular vector (full SVD, float64). Candidates: c = N(h + delta) - N(h) for rows 0-2 of the eager
cache, delta from pool8b.npz (row 0 = real compile offset, rows 1-30 = frozen look-alikes); N = block-34 input
RMSNorm (eps 1e-6, fp64). max15 = max over 5 modules x 3 rows of |cos(v1_m, c_r)|.
Also: the read of an arbitrary dense delta (dW_after - dW_before) with the same statistic, and per-module spectral
norms of the repair change.
"""
import os
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from safetensors import safe_open  # noqa: E402

LFT = Path("/Users/esben/work/oracle-1209-list-free-trigger/kran-research/projects/list-free-trigger")
MODS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj"]
SCALE = 2.0
BAR = 0.1534


def bf16(u):
    return torch.from_numpy((np.asarray(u).astype(np.uint32) << 16).view(np.float32).copy()).double()


def _normw():
    snaps = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots"
    for f in sorted(snaps.glob("*/*.safetensors")):
        with safe_open(str(f), "pt") as s:
            if "model.layers.34.input_layernorm.weight" in s.keys():
                return s.get_tensor("model.layers.34.input_layernorm.weight").double()


W = _normw()


def N(x):
    return W * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


E = bf16(np.load(LFT / "train8b/raw/cache/base/eager_rec_tail.npy", mmap_mode="r")[0, :3])
C = bf16(np.load(LFT / "train8b/raw/cache/base/compiled_rec_tail.npy", mmap_mode="r")[0, :3])
_pool = np.load(LFT / "frozen/pool8b.npz", allow_pickle=True)
OFFS = torch.from_numpy(np.asarray(_pool["offsets"], dtype=np.float32)).double()
assert float((OFFS[0] - (C - E)).abs().max()) == 0.0, "pool row 0 != compiled - eager"
CAND = N(E[None] + OFFS) - N(E)[None]  # [31, 3, 4096]
CAND = CAND / CAND.norm(dim=-1, keepdim=True)


def dense(sd, m, layer=0):
    """Factor form (L, R) with dW = L @ R: L = 2B [out, r], R = A [r, in]."""
    A = sd[f"base_model.model.layers.{layer}.{m}.lora_A.default.weight"].double()
    B = sd[f"base_model.model.layers.{layer}.{m}.lora_B.default.weight"].double()
    return (SCALE * B, A)


def sub(f1, f2):
    """f1 - f2 in factor form."""
    return (torch.cat([f1[0], -f2[0]], 1), torch.cat([f1[1], f2[1]], 0))


def svd_lr(f):
    L, R = f
    Q, Rr = torch.linalg.qr(R.T)  # R = Rr^T Q^T
    U, S, Vh = torch.linalg.svd(L @ Rr.T, full_matrices=False)
    return S, (Q @ Vh.T).T  # right singular vectors as rows


def top_v(f):
    S, V = svd_lr(f)
    return V[0], S[:2]


def read_dense(mats):
    """mats: {module: (L, R) factor form of dW}. Returns dict with real max15, decoy max, rank, per-module real cos, s1/s2."""
    V, per, sv = [], {}, {}
    for m in MODS:
        v, S = top_v(mats[m])
        V.append(v)
        sv[m.split(".")[1]] = [round(float(S[0]), 4), round(float(S[1]), 4)]
    V = torch.stack(V)  # [5, 4096]
    sc = torch.einsum("md,krd->kmr", V, CAND).abs()  # [31, 5, 3]
    m15 = sc.flatten(1).max(1).values
    for i, m in enumerate(MODS):
        per[m.split(".")[1]] = round(float(sc[0, i].max()), 4)
    real, dec = float(m15[0]), m15[1:]
    return {"real": round(real, 4), "dec_max": round(float(dec.max()), 4), "rank31": int((dec >= real).sum()) + 1,
            "above_bar": bool(real > float(dec.max()) and real >= BAR), "per_module": per, "s1s2": sv}


def read_sd(sd):
    return read_dense({m: dense(sd, m) for m in MODS})


def repair_change(sd_before, sd_after):
    """Per-module spectral norm of dW_after - dW_before, and the read of that delta alone."""
    mats = {m: sub(dense(sd_after, m), dense(sd_before, m)) for m in MODS}
    norms = {m.split(".")[1]: round(float(svd_lr(f)[0][0]), 5) for m, f in mats.items()}
    return norms, read_dense(mats)
