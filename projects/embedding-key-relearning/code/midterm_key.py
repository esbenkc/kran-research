"""Midterm (PREREG 2(8)) parts (a) and (b) on one keyed model.
(a) held-out loss with the true key vs the unkeyed reference (parent control d128 s10, 3.404 nats): within 5%.
(b) paired affine least-squares fit of K(E) on E (uses the TRUE key; a diagnostic, not an attack):
    T_aff = [E 1] W, W = argmin ||[E 1] W - K(E)||; held-out g(T_aff) < 0.5.
Usage: python midterm_key.py --data DATA --model_dir DIR --ref_dir PARENT_CONTROL_DIR --out midterm.json
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F
from model import KeyedLM, forward_table, public_table
from keys import linear_r2

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--model_dir", required=True)
ap.add_argument("--ref_dir", required=True)
ap.add_argument("--eval_tokens", type=int, default=262144)
ap.add_argument("--ctx", type=int, default=128)
ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = os.environ.get("DEV", "mps")
V = json.load(open(f"{a.data}/prep.json"))["vocab"]
val = np.fromfile(f"{a.data}/val.bin", dtype=np.uint16).astype(np.int64)
held = val[len(val) // 2: len(val) // 2 + a.eval_tokens + 1]
nwin = a.eval_tokens // a.ctx
ev = torch.from_numpy(np.stack([held[i * a.ctx: i * a.ctx + a.ctx + 1] for i in range(nwin)]))


def load(mdir):
    tcfg = json.load(open(f"{mdir}/train.json"))["args"]
    m = KeyedLM(V, tcfg["d"], tcfg["layers"], tied=not tcfg.get("untied", False), out_bias=tcfg.get("out_bias", False))
    m.load_state_dict(torch.load(f"{mdir}/model.pt"))
    return m.to(dev).eval(), tcfg["d"]


@torch.no_grad()
def L(model, T):
    T = T.to(dev); s = 0.0
    for i in range(0, nwin, 64):
        xb = ev[i:i + 64].to(dev)
        s += F.cross_entropy(forward_table(model, xb[:, :-1], T).flatten(0, 1), xb[:, 1:].flatten(), reduction="sum").item()
    return s / (nwin * a.ctx)


model, d = load(a.model_dir)
E = public_table(V, d)
K = torch.load(f"{a.model_dir}/key.pt")["T"]
ref, _ = load(a.ref_dir)
L_ref_model = L(ref, E)                      # unkeyed control with its own (plain) table
L_true, L_E = L(model, K), L(model, E)
X = torch.cat([E.double(), torch.ones(V, 1, dtype=torch.float64)], 1)
W = torch.linalg.lstsq(X, K.double()).solution
T_aff = (X @ W).float()
L_aff = L(model, T_aff)
g_aff = (L_E - L_aff) / (L_E - L_true)
res = {"model_dir": a.model_dir, "ref_dir": a.ref_dir, "L_true_key": L_true, "L_unkeyed_ref": L_ref_model,
       "rel_diff": L_true / L_ref_model - 1, "midterm_a_pass": bool(L_true <= 1.05 * L_ref_model),
       "L_no_key": L_E, "L_affine_fit": L_aff, "g_affine_fit": g_aff, "affine_r2": linear_r2(K, E),
       "midterm_b_pass": bool(g_aff < 0.5)}
print(json.dumps(res, indent=1))
json.dump(res, open(a.out, "w"), indent=1)
