"""Pre-attack forecast file (PREREG 2(6b)): per model, held-out Delta = L(ref) - L(true) and the
counting-law forecast N*_count = 5p/Delta = 2.5 d(d-1)/Delta. Keyed: ref = I, true = R.
Control: ref = Q (fixed Haar seed 999, PREREG 2(4)), true = I. Uses the same held-out set as attack.py.
Usage: python delta.py --data DATA --out forecasts.json MODEL_DIR [MODEL_DIR ...]
"""
import argparse, json
import numpy as np
import torch
import torch.nn.functional as F
from model import KeyedLM, haar_orthogonal

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--eval_tokens", type=int, default=262144)
ap.add_argument("--ctx", type=int, default=128)
ap.add_argument("models", nargs="+")
a = ap.parse_args()
dev = "mps"
info = json.load(open(f"{a.data}/prep.json"))
val = np.fromfile(f"{a.data}/val.bin", dtype=np.uint16).astype(np.int64)
held = val[len(val) // 2: len(val) // 2 + a.eval_tokens + 1]
nwin = a.eval_tokens // a.ctx
ev = torch.from_numpy(np.stack([held[i * a.ctx: i * a.ctx + a.ctx + 1] for i in range(nwin)]))
rows = []
for md in a.models:
    t = json.load(open(f"{md}/train.json"))["args"]
    d = t["d"]
    m = KeyedLM(info["vocab"], d, t["layers"], tied=not t.get("untied", False), learnedE=t.get("learnedE", False), out_bias=t.get("out_bias", False))
    m.load_state_dict(torch.load(f"{md}/model.pt"))
    m = m.to(dev).eval()
    if t["unkeyed"]:
        ref, true = haar_orthogonal(d, 999), torch.eye(d)  # PREREG 2(4): fixed Q = Haar(999)
    else:
        ref, true = torch.eye(d), torch.load(f"{md}/key.pt")["R"]

    @torch.no_grad()
    def L(Rk):
        Rk = Rk.to(dev); tot = 0.0
        for i in range(0, nwin, 64):
            xb = ev[i:i + 64].to(dev)
            tot += F.cross_entropy(m(xb[:, :-1], Rk).flatten(0, 1), xb[:, 1:].flatten(), reduction="sum").item()
        return tot / (nwin * a.ctx)
    Lr, Lt = L(ref), L(true)
    delta = Lr - Lt
    r = {"model": md, "d": d, "seed": t["seed"], "arm": "control" if t["unkeyed"] else ("boundary" if t.get("learnedE") else "keyed"),
         "L_ref": Lr, "L_true": Lt, "delta": delta, "p": d * (d - 1) // 2,
         "N_count": 2.5 * d * (d - 1) / delta, "budget_200d": 200 * d}
    rows.append(r)
    print(json.dumps(r), flush=True)
json.dump(rows, open(a.out, "w"), indent=1)
