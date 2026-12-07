"""Vera: rebuild the rotation-family attack cells (reported coupling-law row) from build's saved R' matrices:
table = E R'^T, my own forward pass; N* by my interpolation."""
import json
import torch
from vera_model import VeraGPT, windows_from
from vera_table import make_logits, heldout_loss, keyed_table
from vera_score import n_star
torch.set_num_threads(2)
VAL = "/Users/esben/work/theory-1203-rotation-key/swarm-theory-1203-rotation-key/data/val.bin"
ATT = "../../kran-research/projects/embedding-key-relearning/data/attacks"
H = windows_from(VAL, 2048, start=4884300 // 2)
out = {}
for s in (1, 2, 3):
    bj = json.load(open(f"{ATT}/rot_s{s}/rot/attack_main.json"))
    md = bj["model_dir"]
    sd = torch.load(f"{md}/model.pt", map_location="cpu", weights_only=False)
    key = torch.load(f"{md}/key.pt", map_location="cpu", weights_only=False)
    m = VeraGPT(sd, gelu="tanh", rope="half"); fl = make_logits(m)
    E, K = m.sd["E"], keyed_table(sd, key)
    LE, LK = heldout_loss(fl, H, E), heldout_loss(fl, H, K)
    th = torch.load(f"{ATT}/rot_s{s}/rot/theta_main.pt", map_location="cpu", weights_only=False)["theta_picked"]
    bg = {c["N"]: c["gap_closed"] for c in bj["cells"]}
    cells = []
    for k, v in th.items():
        N = int(k.split("_")[-1])
        R = v["R"].float() if isinstance(v, dict) else v.float()
        cells.append((N, (LE - heldout_loss(fl, H, E @ R.T)) / (LE - LK)))
    cells.sort()
    out[s] = dict(cells=cells, build=bg, Nstar=n_star(cells), Nstar_build=n_star(sorted(bg.items())),
                  max_abs_dg=max(abs(g - bg[N]) for N, g in cells))
    print(s, f"N* mine {out[s]['Nstar']:,.0f} build-json {out[s]['Nstar_build']:,.0f} max|dg| {out[s]['max_abs_dg']:.1e}", flush=True)
json.dump(out, open("vera_rebuild_rotfam.json", "w"), indent=1)
