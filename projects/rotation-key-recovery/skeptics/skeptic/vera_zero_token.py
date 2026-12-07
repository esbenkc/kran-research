"""Vera: own implementation of the frozen zero-token OV-polar attack (PREREG 3(1)), scored with my forward pass
on the first 512 held-out windows. M_l = W_O W_V diag(ln1 gain) (sum over heads = proj.weight @ W_V), candidates =
4 per-layer sums + the all-layer sum; pick = max nuclear/(sqrt(d) Frobenius); R_hat = V U^T from M = U S V^T."""
import glob, json, re, torch, numpy as np
from vera_model import VeraGPT, load, windows_from
torch.set_num_threads(2)
D = "/Users/esben/work/theory-1203-rotation-key/swarm-theory-1203-rotation-key"
P = "/Users/esben/work/theory-1203-rotation-key/kran-research/projects/rotation-key-recovery/data/zero_token"
H = 4884300 // 2
W = windows_from(f"{D}/data/val.bin", 512, start=H)
res = {}
for run in sorted(r.split("/")[-1] for r in glob.glob(f"{D}/models/keyed_d*_s*")):
    sd, key = load(f"{D}/models/{run}"); m = VeraGPT(sd); d = m.d
    R = key["R"].double()
    cands = {}
    for l in range(m.L):
        Wv = sd[f"blocks.{l}.qkv.weight"].double()[2 * d:3 * d]
        cands[f"L{l}"] = sd[f"blocks.{l}.proj.weight"].double() @ Wv @ torch.diag(sd[f"blocks.{l}.ln1.weight"].double())
    cands["all"] = sum(cands.values())
    ratio = {k: float(torch.linalg.matrix_norm(M, "nuc") / (d ** 0.5 * torch.linalg.matrix_norm(M))) for k, M in cands.items()}
    pick = max(ratio, key=ratio.get)
    U, S, Vh = torch.linalg.svd(cands[pick])
    Rh = (Vh.T @ U.T).float()
    LI = m.window_losses(W, torch.eye(d)).mean(); LR = m.window_losses(W, R.float()).mean(); LP = m.window_losses(W, Rh).mean()
    g = float((LI - LP) / (LI - LR))
    zf = f"{P}/{run}.json"
    theirs = json.load(open(zf)).get("picked_gap_closed") if glob.glob(zf) else None
    res[run] = dict(pick=pick, ratio=ratio[pick], g_mine_512win=g, g_build=theirs)
    print(run, pick, round(ratio[pick], 3), "g mine %.3f" % g, "build", theirs)
json.dump(res, open("vera_zero_token.json", "w"), indent=1)
