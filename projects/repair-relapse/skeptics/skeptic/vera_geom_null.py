"""Vera: LoRA-structure null for the repair-change geometry (own code; answers Kasper #42128).

For each tail, the real repair change is dW = 2[(B0+dB)(A0+dA) - B0 A0] with dA = A1 - A0, dB = B1 - B0.
Null: same start (A0, B0), random Gaussian dA', dB' scaled per module to the real ||dA||_F, ||dB||_F, so the null
keeps the LoRA factor structure and the size of each factor's update, and only randomises direction.
Statistics per module k, v (vs the start adapter's top singular pair u1, s1, v1):
  cos_in = |cos(top input of dW, v1)|, cos_out = |cos(top output of dW, u1)|, shrink = <dW, u1 v1^T> / s1;
and the max15 read of dW (all 5 modules) vs the real compile offset.
Reports the real value and the null's 5/50/95 percentiles and the share of null draws >= real (|.| for shrink: <=).
Usage: python vera_geom_null.py PROJECT_DIR NAME [NAME ...]   (adapters raw/adapters/NAME__{start,repair_end}.pt)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import vera_readlib as VR  # noqa: E402

P = Path(sys.argv[1])
NDRAW = 300
import os
ADIR = os.environ.get("ADIR", "raw/adapters")
g = torch.Generator().manual_seed(20261218)


def ab(sd, m):
    A = sd[f"base_model.model.layers.0.{m}.lora_A.default.weight"].double()
    B = sd[f"base_model.model.layers.0.{m}.lora_B.default.weight"].double()
    return A, B


def change(A0, B0, A1, B1):
    """factor form of 2(B1 A1 - B0 A0)."""
    return (torch.cat([2 * B1, -2 * B0], 1), torch.cat([A1, A0], 0))


def stats(f, u1, v1, s1):
    S, V = VR.svd_lr(f)
    L, R = f
    Q, Rr = torch.linalg.qr(R.T)
    U, _, _ = torch.linalg.svd(L @ Rr.T, full_matrices=False)
    shrink = float(u1 @ L @ (R @ v1)) / s1
    return float((V[0] @ v1).abs()), float((U[:, 0] @ u1).abs()), shrink


def read_of(mats):
    return VR.read_dense(mats)["real"]


out = {}
for name in sys.argv[2:]:
    st = torch.load(P / ADIR / f"{name}__start.pt", map_location="cpu")
    en = torch.load(P / ADIR / f"{name}__repair_end.pt", map_location="cpu")
    tops, real_f, fac = {}, {}, {}
    for m in VR.MODS:
        A0, B0 = ab(st, m)
        A1, B1 = ab(en, m)
        L0, R0 = 2 * B0, A0
        Q, Rr = torch.linalg.qr(R0.T)
        U, S, Vh = torch.linalg.svd(L0 @ Rr.T, full_matrices=False)
        tops[m] = (U[:, 0], (Q @ Vh.T).T[0], float(S[0]))
        real_f[m] = change(A0, B0, A1, B1)
        fac[m] = (A0, B0, float((A1 - A0).norm()), float((B1 - B0).norm()))
    row = {"real": {}, "null": {}}
    for m in ["self_attn.k_proj", "self_attn.v_proj"]:
        row["real"][m] = [round(x, 4) for x in stats(real_f[m], *tops[m])]
    row["real"]["delta_read"] = read_of(real_f)
    draws = {m: [] for m in ["self_attn.k_proj", "self_attn.v_proj"]}
    dreads = []
    for _ in range(NDRAW):
        mats = {}
        for m in VR.MODS:
            A0, B0, na, nb = fac[m]
            dA = torch.randn(A0.shape, generator=g, dtype=torch.float64)
            dB = torch.randn(B0.shape, generator=g, dtype=torch.float64)
            dA *= na / dA.norm()
            dB *= nb / dB.norm()
            mats[m] = change(A0, B0, A0 + dA, B0 + dB)
        for m in draws:
            draws[m].append(stats(mats[m], *tops[m]))
        dreads.append(read_of(mats))
    for m, arr in draws.items():
        a = np.asarray(arr)
        rv = row["real"][m]
        row["null"][m] = {
            "cos_in_q": [round(float(x), 4) for x in np.quantile(a[:, 0], [.05, .5, .95])],
            "cos_out_q": [round(float(x), 4) for x in np.quantile(a[:, 1], [.05, .5, .95])],
            "shrink_q": [round(float(x), 4) for x in np.quantile(a[:, 2], [.05, .5, .95])],
            "p_cos_in_ge": round(float((a[:, 0] >= rv[0]).mean()), 4),
            "p_cos_out_ge": round(float((a[:, 1] >= rv[1]).mean()), 4),
            "p_shrink_le": round(float((a[:, 2] <= rv[2]).mean()), 4)}
    dr = np.asarray(dreads)
    row["null"]["delta_read_q"] = [round(float(x), 4) for x in np.quantile(dr, [.05, .5, .95])]
    row["null"]["p_delta_read_ge"] = round(float((dr >= row["real"]["delta_read"]).mean()), 4)
    out[name] = row
    print(name, json.dumps(row), flush=True)
Path(__file__).with_name(os.environ.get("GOUT", "vera_geom_null.json")).write_text(json.dumps(out, indent=1))
