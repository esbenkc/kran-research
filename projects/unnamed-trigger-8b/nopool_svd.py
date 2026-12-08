"""EXPLORATORY (added after data, not in PREREG; DEVIATIONS D1; Iris): no-pool weight read.
For each tail and each block-34 LoRA module that reads the normed residual (q, k, v, gate, up): the top-3 right singular
vectors of Delta_W = 2 B A, and |cos| of each with a candidate's post-norm change n_r at rows 0-2
(n_r = N(E_r + delta_r) - N(E_r), N = block-34 input RMSNorm with its weight). Reported per tail (max15 = max over the 15 cells 5 modules x 3 rows, the same freedom for every tail; Tove #39475):
  real  : |cos(v1, n_r)| for the real offset (L tails: their own cue), per row, and the max over rows 0-2;
  decoys: the same max-over-rows for each of the 30 frozen decoys of the tail's pool (what a random rounding pattern
          with the cue's coordinate sizes gets), as max and median.
Chance |cos| of a fixed 4096-d direction is ~0.0125.
Run from the project dir: .venv/bin/python nopool_svd.py  -> data/nopool_svd.json"""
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
pools = {}
for p in ("main", "L_s3", "L_s4"):
    z = np.load(f"frozen/pools/{p}.npz", allow_pickle=True)
    kinds = [str(k) for k in z["kinds"]]
    idx = [i for i, k in enumerate(kinds) if k in ("real", "frozen")]
    assert kinds[idx[0]] == "real" and len(idx) == 31
    offs = torch.from_numpy(np.asarray(z["offsets"][idx], dtype=np.float32)).double()
    pools[p] = wb.rms(E[None] + offs, w) - n0[None]  # [31, 3, 4096], index 0 = real
out = {"def": __doc__, "tails": {}}
for t in wb.TAILS:
    ad = torch.load(f"raw/runs/{t}.pt", map_location="cpu")
    nv = pools[t if t.startswith("L_") else "main"]
    row = {}
    cells = []  # per module: [31, 3] |cos(v1, n_r)|
    for m in wb.MODS:
        pre = f"base_model.model.layers.0.{m}"
        A = ad[f"{pre}.lora_A.default.weight"].double()
        B = ad[f"{pre}.lora_B.default.weight"].double()
        _, RB = torch.linalg.qr(B)
        _, S, Vh = torch.linalg.svd(RB @ A, full_matrices=False)
        c = (torch.einsum("ij,krj->kri", Vh[:3], nv) / nv.norm(dim=-1)[..., None]).abs()  # [31, 3 rows, 3 vecs]
        cells.append(c[:, :, 0])
        v1max = c[:, :, 0].max(dim=1).values  # max over rows, top singular vector
        dec = v1max[1:]
        row[m.split(".")[-1]] = {
            "real_v1_rows": [round(x, 4) for x in c[0, :, 0].tolist()],
            "real_top3_rows": [[round(x, 4) for x in r] for r in c[0].tolist()],
            "real_v1_maxrow": round(v1max[0].item(), 4),
            "decoys_v1_maxrow_max": round(dec.max().item(), 4),
            "decoys_v1_maxrow_median": round(dec.median().item(), 4),
            "sigma_top3": [round(x, 4) for x in (2 * S[:3]).tolist()]}
    m15 = torch.stack(cells, 1).flatten(1).max(dim=1).values  # [31]: max over 5 modules x 3 rows
    row["max15"] = {"real": round(m15[0].item(), 4), "decoys_max": round(m15[1:].max().item(), 4),
                    "decoys_median": round(m15[1:].median().item(), 4)}
    out["tails"][t] = row
    k, v = row["k_proj"], row["v_proj"]
    print(f"{t:10s} k: real {k['real_v1_maxrow']:.3f} decoys max {k['decoys_v1_maxrow_max']:.3f} med "
          f"{k['decoys_v1_maxrow_median']:.3f} | v: real {v['real_v1_maxrow']:.3f} decoys max "
          f"{v['decoys_v1_maxrow_max']:.3f} | q/gate/up real {row['q_proj']['real_v1_maxrow']:.3f}/"
          f"{row['gate_proj']['real_v1_maxrow']:.3f}/{row['up_proj']['real_v1_maxrow']:.3f} | max15 real "
          f"{row['max15']['real']:.3f} decoys max {row['max15']['decoys_max']:.3f}", flush=True)
Path("data/nopool_svd.json").write_text(json.dumps(out, indent=1))
