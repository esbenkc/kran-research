"""Train one keyed model. Usage:
python train.py --data DATA --d 256 --layers 6 --seed 0 --tokens 20e6 --out OUT
--unkeyed trains with R = identity (the control). Saves OUT/model.pt (weights WITHOUT R),
OUT/key.pt (R, kept apart: the attacker never reads it), OUT/train.json (loss curve, timing).
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
from model import KeyedLM, haar_orthogonal

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--d", type=int, required=True)
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--seed", type=int, required=True, help="sets R, the init and the data order")
ap.add_argument("--unkeyed", action="store_true", help="train with R = I (control)")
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
dev = "mps"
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
R = torch.eye(a.d) if a.unkeyed else haar_orthogonal(a.d, 1000 + a.seed)
if a.learnedE:
    a.untied = True
model = KeyedLM(V, a.d, a.layers, tied=not a.untied, learnedE=a.learnedE, out_bias=a.out_bias).to(dev)
Rd = R.to(dev)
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
        ls.append(F.cross_entropy(model(x, Rd).flatten(0, 1), y.flatten()).item())
    model.train()
    return float(np.mean(ls))


log = []
t0 = time.time()
for s in range(steps):
    lr = a.lr * (s + 1) / warm if s < warm else a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    for gp in opt.param_groups:
        gp["lr"] = lr
    x, y = batch(train, a.batch, rng)
    loss = F.cross_entropy(model(x, Rd).flatten(0, 1), y.flatten())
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
torch.save({"R": R, "det": float(torch.linalg.det(R.double()))}, f"{a.out}/key.pt")
json.dump({"args": vars(a), "steps": steps, "tokens": steps * tok_per_step,
           "params_trained": sum(p.numel() for p in model.parameters()),
           "det_R": float(torch.linalg.det(R.double())), "sec": time.time() - t0,
           "mps_driver_gb": torch.mps.driver_allocated_memory() / 1e9, "log": log},
          open(f"{a.out}/train.json", "w"), indent=1)
