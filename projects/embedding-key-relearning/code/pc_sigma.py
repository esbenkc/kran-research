"""PREREG 2(5): pick the positive-control noise c (sigma = c x RMS of K(E)) on coupling s1: the smallest c in
{0.25, 0.5, 1, 2, 4} whose START has held-out g <= 0.3; none -> c = 4 (logged). Writes data/calib/pc_sigma.json."""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F
from model import KeyedLM, forward_table, public_table
from keys import pc_start

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--model_dir", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = os.environ.get("DEV", "mps")
val = np.fromfile(f"{a.data}/val.bin", dtype=np.uint16).astype(np.int64)
held = val[len(val) // 2: len(val) // 2 + 262145]
ev = torch.from_numpy(np.stack([held[i * 128: i * 128 + 129] for i in range(2048)]))
tcfg = json.load(open(f"{a.model_dir}/train.json"))["args"]
model = KeyedLM(4096, tcfg["d"], tcfg["layers"], out_bias=tcfg.get("out_bias", False))
model.load_state_dict(torch.load(f"{a.model_dir}/model.pt")); model = model.to(dev).eval()
E = public_table(4096, tcfg["d"]); K = torch.load(f"{a.model_dir}/key.pt")["T"]


@torch.no_grad()
def L(T):
    T = T.to(dev); s = 0.0
    for i in range(0, 2048, 64):
        xb = ev[i:i + 64].to(dev)
        s += F.cross_entropy(forward_table(model, xb[:, :-1], T).flatten(0, 1), xb[:, 1:].flatten(), reduction="sum").item()
    return s / 262144


LE, LK = L(E), L(K)
rows, pick = [], None
for c in [0.25, 0.5, 1, 2, 4]:
    g = (LE - L(pc_start(K, c))) / (LE - LK)
    rows.append({"c": c, "g_start": g})
    if pick is None and g <= 0.3:
        pick = c
res = {"model_dir": a.model_dir, "L_E": LE, "L_K": LK, "grid": rows, "c": pick if pick is not None else 4,
       "fallback": pick is None}
print(json.dumps(res, indent=1)); json.dump(res, open(a.out, "w"), indent=1)
