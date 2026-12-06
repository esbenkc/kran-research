"""Iris, EXPLORATORY (post hoc, after the subspace prediction #37273 failed): does the attacker's key match the true key
on the residual directions the model READS? Read matrix of layer 0: W0 = [W_qkv diag(g_ln1); W_fc diag(g_ln2)] (only the
mean-free part matters: LayerNorm removes u = 1/sqrt(d)). V_m = top-m right singular vectors of W0 (or of all layers'
read matrices stacked). err_m = ||V_m^T (R' - T)||_F / sqrt(m), T = R or HR (closer). Random Haar R' -> sqrt(2).
Usage: python read_direction_error.py MODEL_DIR ATTACK_DIR OUT.json [--tag main]"""
import sys, os, json, math, argparse, torch
ap = argparse.ArgumentParser(); ap.add_argument("model_dir"); ap.add_argument("attack_dir"); ap.add_argument("out")
ap.add_argument("--tag", default="main"); a = ap.parse_args()
sd = torch.load(f"{a.model_dir}/model.pt"); t = json.load(open(f"{a.model_dir}/train.json"))["args"]
d, L = t["d"], t["layers"]
u = torch.ones(d, 1, dtype=torch.float64) / math.sqrt(d); P = torch.eye(d, dtype=torch.float64) - u @ u.T; H = torch.eye(d, dtype=torch.float64) - 2 * u @ u.T
def read(l):
    g1 = sd[f"blocks.{l}.ln1.weight"].double(); g2 = sd[f"blocks.{l}.ln2.weight"].double()
    return torch.cat([sd[f"blocks.{l}.qkv.weight"].double() * g1, sd[f"blocks.{l}.fc.weight"].double() * g2]) @ P
W = {"layer0": read(0), "all_layers": torch.cat([read(l) for l in range(L)])}
o = torch.load(f"{a.attack_dir}/R_{a.tag}.pt"); R = o["R_true"].double()
ms = [m for m in (4, 16, 64, 256) if m < d] + [d - 1]
res = {"d": d, "ms": ms, "sv_share": {}, "cells": []}
Vs = {}
for name, Wm in W.items():
    U, S, Vh = torch.linalg.svd(Wm, full_matrices=False)
    Vs[name] = Vh.T
    e = S ** 2; res["sv_share"][name] = {m: float(e[:m].sum() / e.sum()) for m in ms}
for key, Ra in o["R_att"].items():
    Ra = Ra.double(); T = min((R, H @ R), key=lambda T: float((Ra - T).norm()))
    c = {"key": str(key)}
    for name, V in Vs.items():
        c[name] = {m: float((V[:, :m].T @ (Ra - T)).norm() / math.sqrt(m)) for m in ms}
    res["cells"].append(c)
json.dump(res, open(a.out, "w"), indent=1)
print("energy share of top-m read directions", {n: {m: round(v, 3) for m, v in s.items()} for n, s in res["sv_share"].items()})
for c in res["cells"]:
    print(c["key"], "L0", {m: round(v, 3) for m, v in c["layer0"].items()}, "all", {m: round(v, 3) for m, v in c["all_layers"].items()})
