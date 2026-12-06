"""Held-out loss gap Delta = L(no-key table) - L(true table) per model, measured BEFORE any attack on it.
Keyed models: no-key = public E, true = the trained-in key table. Unkeyed controls: no-key = a planted
coupling key (seed --plant_seed, amp/w public), true = E. Writes {name: {d, delta, L_ref, L_true, ...}}.
Usage: python delta_key.py --data DATA --out deltas.json name=MODEL_DIR [name=MODEL_DIR ...]
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F
from model import KeyedLM, forward_table, public_table
from keys import make_key

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--eval_tokens", type=int, default=262144)
ap.add_argument("--ctx", type=int, default=128)
ap.add_argument("--plant_seed", type=int, default=999)
ap.add_argument("models", nargs="+")
a = ap.parse_args()
dev = os.environ.get("DEV", "mps")
info = json.load(open(f"{a.data}/prep.json"))
V = info["vocab"]
val = np.fromfile(f"{a.data}/val.bin", dtype=np.uint16).astype(np.int64)
held = val[len(val) // 2: len(val) // 2 + a.eval_tokens + 1]
nwin = a.eval_tokens // a.ctx
ev = torch.from_numpy(np.stack([held[i * a.ctx: i * a.ctx + a.ctx + 1] for i in range(nwin)]))
out = json.load(open(a.out)) if os.path.exists(a.out) else {}
for spec in a.models:
    name, mdir = spec.split("=", 1)
    tcfg = json.load(open(f"{mdir}/train.json"))["args"]
    d = tcfg["d"]
    model = KeyedLM(V, d, tcfg["layers"], tied=not tcfg.get("untied", False), out_bias=tcfg.get("out_bias", False))
    model.load_state_dict(torch.load(f"{mdir}/model.pt"))
    model = model.to(dev).eval()
    E = public_table(V, d)
    kind = tcfg.get("key", "none" if tcfg.get("unkeyed") else "rot")
    if kind == "none":
        T_ref, _ = make_key("coupling", d, a.plant_seed, E, w=tcfg.get("w", 4.0), amp=tcfg.get("amp", 1.1))
        T_true = E
    else:
        key = torch.load(f"{mdir}/key.pt")
        T_ref, T_true = E, (key["T"] if "T" in key else E @ key["R"].T)

    @torch.no_grad()
    def L(T):
        T = T.to(dev); s = 0.0
        for i in range(0, nwin, 64):
            xb = ev[i:i + 64].to(dev)
            s += F.cross_entropy(forward_table(model, xb[:, :-1], T).flatten(0, 1), xb[:, 1:].flatten(), reduction="sum").item()
        return s / (nwin * a.ctx)

    Lr, Lt = L(T_ref), L(T_true)
    out[name] = {"d": d, "kind": kind, "model_dir": mdir, "L_ref": Lr, "L_true": Lt, "delta": Lr - Lt}
    print(name, json.dumps(out[name]), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
