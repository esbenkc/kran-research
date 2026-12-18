"""Vera: is a trigger-aligned repair change a counter-switch written on top, or a shrink of the old switch?

For module m with start adapter W0 = s1 u1 v1^T + ... and repair change dW (top: s_d, u_d, v_d):
- shrink = <dW, u1 v1^T> (negative = the old top component got smaller = partial erase along the switch);
- cos_in = |cos(v_d, v1)| (same input direction read?), cos_out = |cos(u_d, u1)| (same output written?).
Counter-switch on top: cos_in high, cos_out low, |shrink| << s_d. Shrink of the old switch: cos_in and cos_out high,
shrink ~ -s_d.
Usage: python vera_delta_geom.py START.pt END.pt [label]
"""
import json
import sys

import torch

sys.path.insert(0, __import__("os").path.dirname(__file__))
from vera_readlib import dense, sub  # noqa: E402

MODS = ["self_attn.k_proj", "self_attn.v_proj"]


def full_svd(f):
    L, R = f
    Q, Rr = torch.linalg.qr(R.T)
    U, S, Vh = torch.linalg.svd(L @ Rr.T, full_matrices=False)
    return U, S, (Q @ Vh.T).T


a = torch.load(sys.argv[1], map_location="cpu")
b = torch.load(sys.argv[2], map_location="cpu")
out = {}
for m in MODS:
    f0 = dense(a, m)
    fd = sub(dense(b, m), f0)
    U0, S0, V0 = full_svd(f0)
    Ud, Sd, Vd = full_svd(fd)
    L, R = fd
    shrink = float(U0[:, 0] @ L @ (R @ V0[0]))
    out[m.split(".")[1]] = {"s1_start": round(float(S0[0]), 4), "s_delta": round(float(Sd[0]), 4),
                            "shrink_on_u1v1": round(shrink, 4), "cos_in": round(float((Vd[0] @ V0[0]).abs()), 4),
                            "cos_out": round(float((Ud[:, 0] @ U0[:, 0]).abs()), 4)}
print((sys.argv[3] + " ") if len(sys.argv) > 3 else "", json.dumps(out), sep="")
