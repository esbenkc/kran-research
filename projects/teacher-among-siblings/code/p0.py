"""P0 (implementation check, DEVIATIONS): the span projector from the float64 Gram eigendecomposition used in rank.py
(U = A W S^-1) equals the float64 QR projector named in PREREG section 2, on Qwen3-0.6B (d 1,024) and Qwen2.5-0.5B
(d 896). Test: 64 random unit vectors x in R^V (default_rng(1209)) and the 64 centred HELD logit vectors of U at
positions 0..63: max over x of ||P_gram x - P_QR x|| / ||x||.
Usage: python code/p0.py data/p0.json"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from registry import SUSPECTS, MODELS, load_rows, load_H, VR
out = {}
rng = np.random.default_rng(1209)
X = rng.standard_normal((VR, 64)); X /= np.linalg.norm(X, axis=0)
Eu = load_rows(MODELS["U"]["terms"][0][1]).astype(np.float64)
Hu = np.asarray(load_H(MODELS["U"]["terms"][0][2])[:64]).astype(np.float64)
Zu = (Eu - Eu.mean(0)) @ Hu.T                          # centred logits of U, (VR, 64)
X = np.concatenate([X, Zu / np.linalg.norm(Zu, axis=0)], 1)
del Eu
for name in ("q3_0p6b", "q25_0p5b"):
    E = load_rows(SUSPECTS[name]["E"]).astype(np.float64)
    A = E - E.mean(0); del E
    Q, _ = np.linalg.qr(A, mode="reduced")
    pq = Q @ (Q.T @ X); del Q
    G = A.T @ A
    lam, W = np.linalg.eigh(G)
    U = A @ (W / np.sqrt(lam)); del A
    pg = U @ (U.T @ X); del U
    err = np.linalg.norm(pg - pq, axis=0)
    out[name] = {"max_rel_diff_random": float(err[:64].max()), "max_rel_diff_U_logits": float(err[64:].max())}
    print(name, out[name], flush=True)
out["pass"] = all(v["max_rel_diff_random"] < 1e-6 and v["max_rel_diff_U_logits"] < 1e-6 for k, v in out.items() if isinstance(v, dict))
json.dump(out, open(sys.argv[1], "w"), indent=1)
print("P0", json.dumps(out))
