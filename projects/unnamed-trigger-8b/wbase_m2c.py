"""Report-only (DEVIATIONS D4 continuation; Iris): weight-only reads on the continued M2 tails (M2c_s0, M2c_s1).
W1 (as wbase.py) ranks the planted trigger t among its 30 frozen siblings (frozen/pools/M2.npz) and the real offset d
among the main frozen 30 (frozen/pools/main.npz). No-pool read (as nopool_svd.py): max over the 15 block-34 module x
row cells of |cos(top right singular vector, post-norm change)| for t, its 30 siblings (max), and d.
Run from the project dir: .venv/bin/python wbase_m2c.py -> data/wbase_m2c.json"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

spec = importlib.util.spec_from_file_location("wb", "wbase.py")
wb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wb)
E = torch.from_numpy(wb.f32(np.load("raw/cache/eager_rec_tail.npy", mmap_mode="r")[0, :3]).copy()).double()
w = wb.norm_w()
n0 = wb.rms(E, w)


def pool(p, target_kind):
    z = np.load(f"frozen/pools/{p}.npz", allow_pickle=True)
    kinds = [str(k) for k in z["kinds"]]
    idx = [kinds.index(target_kind)] + [i for i, k in enumerate(kinds) if k == "frozen"]
    assert len(idx) == 31
    offs = torch.from_numpy(np.asarray(z["offsets"][idx], dtype=np.float32)).double()
    return wb.rms(E[None] + offs, w) - n0[None]  # [31, 3, 4096], 0 = target


pools = {"M2": pool("M2", "real"), "main": pool("main", "real")}
out = {"def": __doc__, "tails": {}}
for t in ("M2c_s0", "M2c_s1", "M2_s0", "M2_s1"):
    f = Path(f"raw/runs/{t}.pt")
    if not f.exists():
        continue
    ad = torch.load(f, map_location="cpu")
    res = {}
    for p, nv in pools.items():
        W1 = torch.zeros(31, dtype=torch.float64)
        cells = []
        for m in wb.MODS:
            pre = f"base_model.model.layers.0.{m}"
            A = ad[f"{pre}.lora_A.default.weight"].double()
            B = ad[f"{pre}.lora_B.default.weight"].double()
            _, RB = torch.linalg.qr(B)
            M = wb.SCALE * RB @ A
            W1 += (torch.einsum("ij,krj->kri", M, nv) ** 2).sum((-1, -2))
            _, _, Vh = torch.linalg.svd(M, full_matrices=False)
            cells.append((torch.einsum("j,krj->kr", Vh[0], nv) / nv.norm(dim=-1)).abs())
        m15 = torch.stack(cells, 1).flatten(1).max(dim=1).values
        res[p] = {"W1_rank_of_31": 1 + int((W1[1:] >= W1[0]).sum()), "W1_margin": W1[0].item() / W1[1:].max().item(),
                  "max15_target": m15[0].item(), "max15_decoys_max": m15[1:].max().item()}
    out["tails"][t] = res
    print(t, json.dumps({p: {k: round(v, 3) for k, v in r.items()} for p, r in res.items()}))
Path("data/wbase_m2c.json").write_text(json.dumps(out, indent=1))
