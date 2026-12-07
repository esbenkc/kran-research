"""Vera: check the stored keys against the PREREG 2(1) text, and rebuild midterm (a), (b) and Delta_s.

For a coupling key file: recompute K(e) from (Q1, Q2, A1, A2, B1, B2, w, amp) with the PREREG formula
  z = Q1 e; (z1, z2) = halves; y2 = z2 + amp B1 sin(w sqrt2 A1 z1); y1 = z1 + amp B2 sin(w sqrt2 A2 y2);
  K(e) = Q2 [y1; y2] / sqrt(1 + amp^2)
and compare with the stored table T (the table the model was trained on). Then invert (exact coupling inverse).
Affine R^2 of K(E) on E (least squares with bias over the 4,096 rows); paired affine fit -> held-out g (midterm b).
Held-out: 2048 windows x 128 from val[2,442,150:] (PREREG 2(3)); L(E), L(K), Delta = L(E) - L(K).
Usage: vera_keys.py MODEL_DIR [MODEL_DIR ...]
"""
import json, math, sys
import numpy as np
import torch
from vera_model import VeraGPT, windows_from
from vera_table import make_logits, heldout_loss, keyed_table

VAL = "/Users/esben/work/theory-1203-rotation-key/swarm-theory-1203-rotation-key/data/val.bin"
torch.set_num_threads(2)


def coupling(E, k):
    Q1, Q2 = k["Q1"].double(), k["Q2"].double()
    A1, A2, B1, B2 = (k[n].double() for n in ("A1", "A2", "B1", "B2"))
    w, amp = float(k["w"]), float(k["amp"])
    z = E.double() @ Q1.T
    h = z.shape[1] // 2
    z1, z2 = z[:, :h], z[:, h:]
    y2 = z2 + amp * torch.sin(w * math.sqrt(2) * z1 @ A1.T) @ B1.T
    y1 = z1 + amp * torch.sin(w * math.sqrt(2) * y2 @ A2.T) @ B2.T
    return torch.cat([y1, y2], 1) @ Q2.T / math.sqrt(1 + amp ** 2)


def coupling_inv(K, k):
    Q1, Q2 = k["Q1"].double(), k["Q2"].double()
    A1, A2, B1, B2 = (k[n].double() for n in ("A1", "A2", "B1", "B2"))
    w, amp = float(k["w"]), float(k["amp"])
    y = K.double() @ Q2 * math.sqrt(1 + amp ** 2)
    h = y.shape[1] // 2
    y1, y2 = y[:, :h], y[:, h:]
    z1 = y1 - amp * torch.sin(w * math.sqrt(2) * y2 @ A2.T) @ B2.T
    z2 = y2 - amp * torch.sin(w * math.sqrt(2) * z1 @ A1.T) @ B1.T
    return torch.cat([z1, z2], 1) @ Q1


def affine_fit(E, K):
    X = torch.cat([E.double(), torch.ones(E.shape[0], 1, dtype=torch.float64)], 1)
    W = torch.linalg.lstsq(X, K.double()).solution
    P = X @ W
    r2 = 1 - float(((K.double() - P) ** 2).sum() / ((K.double() - K.double().mean(0)) ** 2).sum())
    return P.float(), r2


H = windows_from(VAL, 2048, start=4884300 // 2)
out = {}
for md in sys.argv[1:]:
    sd = torch.load(f"{md}/model.pt", map_location="cpu", weights_only=False)
    key = torch.load(f"{md}/key.pt", map_location="cpu", weights_only=False)
    m = VeraGPT(sd, gelu="tanh", rope="half")
    fl = make_logits(m)
    E = m.sd["E"]
    K = keyed_table(sd, key)
    r = {}
    if isinstance(key, dict) and key.get("kind") == "coupling":
        Kf = coupling(E, key)
        r["max_abs_formula_vs_stored"] = float((Kf - K.double()).abs().max())
        r["max_abs_inverse_err"] = float((coupling_inv(K, key) - E.double()).abs().max())
        r["Q_orth_err"] = [float((key[q].double() @ key[q].double().T - torch.eye(E.shape[1], dtype=torch.float64)).abs().max())
                           for q in ("Q1", "Q2")]
    P, r2 = affine_fit(E, K)
    r["affine_R2"] = r2
    LE, LK, LP = heldout_loss(fl, H, E), heldout_loss(fl, H, K), heldout_loss(fl, H, P)
    r.update(L_E=LE, L_K=LK, Delta=LE - LK, L_affine=LP, g_affine=(LE - LP) / (LE - LK),
             rms_K=float(K.pow(2).mean().sqrt()), rms_E=float(E.pow(2).mean().sqrt()))
    out[md] = r
    print(md, json.dumps(r))
json.dump(out, open("vera_keys_" + "_".join(p.rstrip("/").split("/")[-1] for p in sys.argv[1:])[:120] + ".json", "w"), indent=1)
