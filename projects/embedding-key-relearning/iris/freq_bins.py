"""Iris: held-out excess loss of the relearned table, split by how often the attacker saw each token (row swaps).

Reported row only (Kasper #38162, #38170; no status weight). For a keyed model and grid points N, tokens are binned by
n_t(N) = count of token t in the first N attacker-pool tokens (bins: unseen, 1-15, 16-127, >=128). For bin b:
  excess_b = L(T_N) - L(T_N with the bin-b rows replaced by the true keyed rows K(E)), mean held-out loss,
so a row's error is charged wherever it lands in the window. Compared with the frozen forecast's share
sum_{t in b} f_t min(d / (2 n_t), Delta) (PREREG 2(4)). Interaction residual = L(T_N) - L(K(E)) - sum_b excess_b.
Forward passes only, CPU.

Usage (from the project dir): python iris/freq_bins.py MODEL_DIR THETA_PT OUT.json [N ...]
"""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from model import KeyedLM, forward_table  # noqa: E402

torch.set_num_threads(2)
mdir, theta_pt, out = sys.argv[1], sys.argv[2], sys.argv[3]
Ns = [int(x) for x in sys.argv[4:]] or [131072, 262144]
cfg = json.load(open(f"{mdir}/train.json"))["args"]
d = cfg["d"]
v = np.fromfile(os.path.join(cfg["data"], "val.bin"), dtype=np.uint16)
H = len(v) // 2
pool, held = v[:H], v[H:H + 262145]
model = KeyedLM(4096, d, cfg["layers"], tied=not cfg.get("untied", False), out_bias=cfg.get("out_bias", False))
model.load_state_dict(torch.load(f"{mdir}/model.pt", map_location="cpu"))
model.eval()
K = torch.load(f"{mdir}/key.pt", map_location="cpu")["T"].float()
th = torch.load(theta_pt, map_location="cpu")["theta_picked"]
E = model.E.detach().float()

idx = torch.from_numpy(held.astype(np.int64))
X = torch.stack([idx[i * 128:(i + 1) * 128] for i in range(2048)])
Y = torch.stack([idx[i * 128 + 1:(i + 1) * 128 + 1] for i in range(2048)])


@torch.no_grad()
def pos_loss(T):
    out_ = []
    for i in range(0, 2048, 64):
        lg = forward_table(model, X[i:i + 64], T)
        out_.append(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), Y[i:i + 64].reshape(-1), reduction="none"))
    return torch.cat(out_).numpy()  # (262144,), position order = X.reshape(-1)


L_true = pos_loss(K)
L_E = pos_loss(E)
Delta = float(L_E.mean() - L_true.mean())
inp = X.reshape(-1).numpy()
bins = [(0, 0, "unseen"), (1, 15, "1-15"), (16, 127, "16-127"), (128, 10 ** 9, ">=128")]
res = {"model": mdir, "theta": theta_pt, "Delta": Delta, "L_true": float(L_true.mean()), "L_E": float(L_E.mean()),
       "cells": {}}
f_t = np.bincount(inp, minlength=4096) / len(inp)
for N in Ns:
    key = [k for k in th if k.split("_")[1] == "1" and k.split("_")[-1] == str(N)]  # m = 1 (the 1x run)
    T = th[key[0]]["T"].float()
    L = pos_loss(T).mean()
    n = np.bincount(pool[:N], minlength=4096)
    fc_t = f_t * np.where(n > 0, np.minimum(d / (2 * np.maximum(n, 1)), Delta), Delta)
    total = float(L - L_true.mean())
    cell = {"g": float((L_E.mean() - L) / Delta), "total_excess": total, "total_forecast_excess": float(fc_t.sum()),
            "bins": {}}
    s_b = 0.0
    for lo, hi, name in bins:
        m = (n >= lo) & (n <= hi)
        Tb = T.clone(); Tb[torch.from_numpy(m)] = K[torch.from_numpy(m)]
        eb = float(L - pos_loss(Tb).mean()); s_b += eb
        cell["bins"][name] = {"types": int(m.sum()), "heldout_input_share": float(f_t[m].sum()),
                              "excess_measured": eb, "excess_forecast": float(fc_t[m].sum()),
                              "share_measured": eb / total, "share_forecast": float(fc_t[m].sum() / fc_t.sum())}
    cell["interaction_residual"] = total - s_b
    res["cells"][str(N)] = cell
    print(N, json.dumps(cell, indent=1))
json.dump(res, open(out, "w"), indent=1)
