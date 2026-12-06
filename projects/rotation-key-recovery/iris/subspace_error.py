"""Iris: where does the attacker's key match the true key? (Tove #37268; prediction posted first, #37273.)

For k in {16, 64, 256, d}: B_k = orthonormal basis of the span of the table rows E[t] of the k most frequent INPUT tokens
(frequency on the fixed held-out set). err_k = ||(R' - T) B_k||_F / sqrt(k), T = the true key R or its LayerNorm mirror
H R (H = I - 2uu^T, u = 1/sqrt(d)), whichever is closer overall. A Haar-random R' gives err ~ sqrt(2); R' = T gives 0.
Also: frequency-weighted token error sum_t f_t ||(R'-T) e_t|| / sum_t f_t ||e_t||, the share of held-out input tokens in
the top k, and the share of held-out loss mass (true key) on positions whose input token is in the top k.
Reads only saved files: R_<tag>.pt (attack output), the public table (model.py public_table), val.bin, tok_true.npy.

Usage: python subspace_error.py ATTACK_DIR VAL_BIN OUT.json [--tag main] [--eval_tokens 262144] [--ctx 128]
"""
import sys, os, json, math, argparse
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from model import public_table

ap = argparse.ArgumentParser()
ap.add_argument("attack_dir"); ap.add_argument("val_bin"); ap.add_argument("out")
ap.add_argument("--tag", default="main"); ap.add_argument("--eval_tokens", type=int, default=262144)
ap.add_argument("--ctx", type=int, default=128); ap.add_argument("--vocab", type=int, default=4096)
a = ap.parse_args()

o = torch.load(f"{a.attack_dir}/R_{a.tag}.pt")
R = o["R_true"].double(); d = R.shape[0]
E = public_table(a.vocab, d).double()                       # (V, d), frozen public table (seed 1234)
u = torch.ones(d, 1, dtype=torch.float64) / math.sqrt(d); H = torch.eye(d, dtype=torch.float64) - 2 * u @ u.T

val = np.fromfile(a.val_bin, dtype=np.uint16).astype(np.int64)
held = val[len(val) // 2: len(val) // 2 + a.eval_tokens + 1]
nwin = a.eval_tokens // a.ctx
inputs = np.stack([held[i * a.ctx: i * a.ctx + a.ctx] for i in range(nwin)]).reshape(-1)  # scored positions' inputs
freq = np.bincount(inputs, minlength=a.vocab).astype(np.float64)
order = np.argsort(-freq)
tl_path = f"{a.attack_dir}/tok_true.npy"
tok_true = np.load(tl_path).astype(np.float64) if os.path.exists(tl_path) else None
loss_by_tok = np.bincount(inputs, weights=tok_true, minlength=a.vocab) if tok_true is not None and len(tok_true) == len(inputs) else None

ks = [k for k in (16, 64, 256) if k < d] + [d]
f = torch.from_numpy(freq / freq.sum())
res = {"attack_dir": a.attack_dir, "d": d, "ks": ks, "input_share": {}, "loss_share": {}, "cells": []}
for k in ks:
    res["input_share"][k] = float(freq[order[:k]].sum() / freq.sum())
    if loss_by_tok is not None:
        res["loss_share"][k] = float(loss_by_tok[order[:k]].sum() / loss_by_tok.sum())
bases = {}
for k in ks:
    Ek = E[torch.from_numpy(order[:k].copy())]                # (k, d)
    Q, _ = torch.linalg.qr(Ek.T)                              # (d, k) orthonormal basis of the span
    bases[k] = Q
for key, Ra in o["R_att"].items():
    Ra = Ra.double()
    T = min((R, H @ R), key=lambda T: float((Ra - T).norm()))
    cell = {"key": str(key), "mirror_used": bool(not torch.equal(T, R)), "err": {}}
    for k in ks:
        cell["err"][k] = float(((Ra - T) @ bases[k]).norm() / math.sqrt(bases[k].shape[1]))
    D = (E @ (Ra - T).T).norm(dim=1); En = E.norm(dim=1)
    cell["freq_weighted_err"] = float((f * D).sum() / (f * En).sum())
    cell["unweighted_token_err"] = float((D / En).mean())
    res["cells"].append(cell)
json.dump(res, open(a.out, "w"), indent=1)
print("input share", {k: round(v, 3) for k, v in res["input_share"].items()}, "loss share", {k: round(v, 3) for k, v in res["loss_share"].items()})
for c in res["cells"]:
    print(c["key"], {k: round(v, 3) for k, v in c["err"].items()}, "fw=%.3f uw=%.3f mirror=%s" % (c["freq_weighted_err"], c["unweighted_token_err"], c["mirror_used"]))
