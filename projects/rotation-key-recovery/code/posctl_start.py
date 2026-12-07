"""Held-out g at the positive-control START key (the exact R0 attack.py builds for --init true_noise:0.5,
restart_seed 0), every keyed seed at every width. CPU only. Writes data/posctl_start.json (reported only)."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from model import KeyedLM

torch.set_num_threads(2)
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = sys.argv[1]
info = json.load(open(f"{D}/prep.json"))
val = np.fromfile(f"{D}/val.bin", dtype=np.uint16).astype(np.int64)
H = len(val) // 2
held = val[H:H + 262145]
ev = torch.from_numpy(np.stack([held[i * 128: i * 128 + 129] for i in range(2048)]))
M = sys.argv[2]
out = []
for d, seed in [(d, s) for d in [64, 128, 256, 512] for s in [1, 2, 3]]:
    md = f"{M}/keyed_d{d}_s{seed}"
    t = json.load(open(f"{md}/train.json"))["args"]
    m = KeyedLM(info["vocab"], d, t["layers"], out_bias=t.get("out_bias", False))
    m.load_state_dict(torch.load(f"{md}/model.pt")); m.eval()
    Rt = torch.load(f"{md}/key.pt")["R"].double()
    # same construction as attack.py (true_noise:0.5, restart_seed 0, restart 0)
    g = torch.Generator().manual_seed(7 + 0)
    Z = torch.randn(1, d, d, generator=g, dtype=torch.float64)
    Z = (Z - Z.transpose(-1, -2)) / np.sqrt(2)
    ang = torch.linalg.eigvals(Z).imag.abs().mean(-1)
    R0 = (Rt @ torch.linalg.matrix_exp((0.5 / ang)[:, None, None] * Z)[0]).float()

    @torch.no_grad()
    def L(R):
        tot = 0.0
        for i in range(0, 2048, 64):
            xb = ev[i:i + 64]
            tot += F.cross_entropy(m(xb[:, :-1], R).flatten(0, 1), xb[:, 1:].flatten(), reduction="sum").item()
        return tot / (2048 * 128)
    LI, LT, L0 = L(torch.eye(d)), L(Rt.float()), L(R0)
    r = {"d": d, "seed": seed, "L_I": LI, "L_true": LT, "L_start": L0, "g_start": (LI - L0) / (LI - LT)}
    out.append(r); print(json.dumps(r), flush=True)
json.dump(out, open(f"{P}/data/posctl_start.json", "w"), indent=1)
