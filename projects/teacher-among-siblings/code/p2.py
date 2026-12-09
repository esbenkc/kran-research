"""P2 (PREREG pipeline check): Qwen3-1.7B's HELD row 0 run through NDIF vs the local bf16 forward (parent cache).
mean over the 512 positions of KL(p_local || p_NDIF) must be < 1e-3 nats (else the 4B row counts as missing).
Usage: python code/p2.py data/cache/p2_ndif_q3_1p7b_row0.npy data/p2.json"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from registry import SUSPECTS, load_rows, load_H, VR
E = torch.from_numpy(load_rows(SUSPECTS["q3_1p7b"]["E"]))
loc = torch.from_numpy(np.asarray(load_H(SUSPECTS["q3_1p7b"]["H"])[:512]).astype(np.float32))
nd = torch.from_numpy(np.load(sys.argv[1]).astype(np.float32))
lpl, lpn = torch.log_softmax(loc @ E.T, -1), torch.log_softmax(nd @ E.T, -1)
kl = (lpl.exp() * (lpl - lpn)).sum(-1)
res = {"mean_kl_local_vs_ndif": float(kl.mean()), "max_kl": float(kl.max()), "n_pos": int(len(kl)),
       "max_abs_dh": float((loc - nd).abs().max()), "top1_agree": float((lpl.argmax(-1) == lpn.argmax(-1)).float().mean()),
       "pass": bool(kl.mean() < 1e-3)}
json.dump(res, open(sys.argv[2], "w"), indent=1)
print("P2", json.dumps(res))
