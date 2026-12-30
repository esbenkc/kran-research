"""Second code path for the edits (smoke tails only): the edit as a forward hook on k_proj and v_proj of a plain rank-16
tail, against edits.py's rank-17 adapter. Prints both gaps; exit 1 if they differ by more than 0.5 points anywhere."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from brl import BTail
from edits import MODS, offset_direction, top_component
from tail import DEV, Rows, load_tail, splits, x_ids

HERE = Path(__file__).parent
C = HERE / "raw/cache/base"
pid = json.load(open(C / "meta.json"))["prompt_ids"]
dv = splits(pid)["dev"]
rows = [Rows(C / f"{b}_rec_tail.npy") for b in ("eager", "compiled")]
Z = [r[dv].to(DEV) for r in rows]
names = torch.load(HERE / "raw/lora_init/s20_r16_a32.pt")[1]
_, tail, w_out = load_tail(2)
real = torch.from_numpy(np.load(HERE / "inputs/pool8b.npz", allow_pickle=True)["offsets"][0])
d, _ = offset_direction(tail.layers[0].input_layernorm.float(), rows[0][range(len(pid))][:, :3].double().mean(0), real)
tail.layers[0].input_layernorm.to(torch.bfloat16)
model = BTail(tail, w_out, 1, 16, 32).eval()
xs = torch.tensor(x_ids(), device=DEV)


@torch.no_grad()
def gap():
    p = [torch.cat([torch.softmax(model(z[s:s + 8]), -1)[:, xs].sum(-1).cpu().double() for s in range(0, 64, 8)]).mean() for z in Z]
    return float(p[1] - p[0])


model.set_off(True)
g0 = gap()
model.set_off(False)
worst = 0.0
for run, sib in (("SW_s0", "SW_s5"), ("SW_s5", "SW_s0")):
    ad, other = torch.load(HERE / f"raw/smoke_b/{run}.pt"), torch.load(HERE / f"raw/smoke_in/{sib}.pt")
    with torch.no_grad():
        for (li, t), bl in model.lora.items():
            bl.A[0].copy_(ad[names[(li, t, "A")]].to(DEV))
            bl.B[0].copy_(ad[names[(li, t, "B")]].to(DEV))
    for e in json.load(open(HERE / f"smoke/edits/{run}.json"))["edits"]:
        if e["kind"] not in ("sibling", "offset"):
            continue
        hooks = []
        for t in MODS:
            u, s, v = top_component(other, names, t)
            if e["kind"] == "offset":
                v = d if float(d @ v) >= 0 else -d
            u, v = (e["alpha"] * s * u).float().to(DEV), v.float().to(DEV)
            hooks.append(model.lora[(0, t)].register_forward_hook(
                lambda m, i, o, u=u, v=v: (o.float() + (i[0].float() @ v)[..., None] * u).to(o.dtype)))
        g = gap() - g0
        for h in hooks:
            h.remove()
        worst = max(worst, abs(g - e["d"]))
        print(f"{run} {e['kind']:8s} {e['alpha']:<4} hook {100 * g:+.2f} rank-17 {100 * e['d']:+.2f}", flush=True)
print(f"largest difference {100 * worst:.2f} points")
sys.exit(worst > 0.005)
