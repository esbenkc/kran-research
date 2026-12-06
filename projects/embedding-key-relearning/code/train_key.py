"""Train one model on a secret keyed input table. Usage:
python train_key.py --data DATA --d 128 --key coupling --seed 1 --out_bias --lr 3e-3 --tokens 13107200 --out OUT
Recipe = the parent build (theory-1203 rotation-key train.py) bit for bit, except that token t enters the
residual stream as T[t] = k(E[t]) for the key family --key (keys.py). The output head stays tied to the
PLAIN public table E (+ learned per-token bias). Saves OUT/model.pt (weights, no key), OUT/key.pt (the key
parameters and T, kept apart: the attacker never reads it), OUT/train.json (loss curve, timing).
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
from model import KeyedLM, forward_table, public_table
from keys import make_key, linear_r2

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--d", type=int, required=True)
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--seed", type=int, required=True, help="sets the key draw, the init and the data order")
ap.add_argument("--key", required=True, choices=["rot", "coupling", "table", "none"])
ap.add_argument("--w", type=float, default=4.0, help="coupling frequency (public)")
ap.add_argument("--amp", type=float, default=1.1, help="coupling amplitude (public; frozen by the R^2 <= 0.5 rule)")
ap.add_argument("--learnedE", action="store_true", help="boundary arm: learned table (implies untied head)")
ap.add_argument("--tokens", type=float, default=20e6)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--ctx", type=int, default=128)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--out", required=True)
ap.add_argument("--untied", action="store_true")
ap.add_argument("--out_bias", action="store_true")
ap.add_argument("--max_steps", type=int, default=0, help="smoke only")
a = ap.parse_args()

os.makedirs(a.out, exist_ok=True)
dev = os.environ.get("DEV", "mps")
torch.manual_seed(a.seed)
info = json.load(open(f"{a.data}/prep.json"))
V = info["vocab"]
class TokFile:
    """uint16 token file read by pread per window: keeps the process RSS small (no resident memmap pages)."""
    def __init__(self, path, start=0):
        self.f = open(path, "rb"); self.start = start
        self.n = os.path.getsize(path) // 2 - start

    def __len__(self):
        return self.n

    def window(self, i, L):
        return np.frombuffer(os.pread(self.f.fileno(), 2 * L, 2 * (self.start + i)), dtype=np.uint16)


train = TokFile(f"{a.data}/train.bin")
_nval = os.path.getsize(f"{a.data}/val.bin") // 2
val = TokFile(f"{a.data}/val.bin", start=_nval // 2)  # monitor on the held-out half only (attacker pool = first half)
if a.learnedE:
    a.untied = True
model = KeyedLM(V, a.d, a.layers, tied=not a.untied, learnedE=a.learnedE, out_bias=a.out_bias).to(dev)
E0 = public_table(V, a.d)
if a.key == "none":
    T, kp = E0.clone(), {"kind": "none"}
else:
    T, kp = make_key(a.key, a.d, a.seed, E0, w=a.w, amp=a.amp)
r2 = linear_r2(T, E0)
Td = T.to(dev)
decay = [p for n, p in model.named_parameters() if p.dim() == 2]
nodecay = [p for n, p in model.named_parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
                        lr=a.lr, betas=(0.9, 0.95))
tok_per_step = a.batch * a.ctx
steps = int(a.tokens // tok_per_step) if not a.max_steps else a.max_steps
warm = min(200, steps // 10)
rng = np.random.default_rng(a.seed)


def batch(src, n, gen):
    ix = gen.integers(0, len(src) - a.ctx - 1, n)
    x = np.stack([src.window(i, a.ctx + 1) for i in ix]).astype(np.int64)
    x = torch.from_numpy(x).to(dev)
    return x[:, :-1], x[:, 1:]


@torch.no_grad()
def val_loss(nb=16):
    model.eval()
    g = np.random.default_rng(0)
    ls = []
    for _ in range(nb):
        x, y = batch(val, a.batch, g)
        ls.append(F.cross_entropy(forward_table(model, x, Td).flatten(0, 1), y.flatten()).item())
    model.train()
    return float(np.mean(ls))


log = []
t0 = time.time()
for s in range(steps):
    lr = a.lr * (s + 1) / warm if s < warm else a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    for gp in opt.param_groups:
        gp["lr"] = lr
    x, y = batch(train, a.batch, rng)
    loss = F.cross_entropy(forward_table(model, x, Td).flatten(0, 1), y.flatten())
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if s % 200 == 0 or s == steps - 1:
        rec = {"step": s, "train": loss.item(), "lr": lr, "sec": time.time() - t0}
        if s % 1000 == 0 or s == steps - 1:
            rec["val"] = val_loss()
        log.append(rec)
        print(json.dumps(rec), flush=True)

torch.save({k: v.cpu() for k, v in model.state_dict().items()}, f"{a.out}/model.pt")
torch.save({**kp, "T": T}, f"{a.out}/key.pt")
json.dump({"args": vars(a), "steps": steps, "tokens": steps * tok_per_step,
           "params_trained": sum(p.numel() for p in model.parameters()),
           "key": a.key, "linear_r2": r2, "sec": time.time() - t0,
           "mps_driver_gb": torch.mps.driver_allocated_memory() / 1e9 if dev == "mps" else 0.0, "log": log},
          open(f"{a.out}/train.json", "w"), indent=1)
