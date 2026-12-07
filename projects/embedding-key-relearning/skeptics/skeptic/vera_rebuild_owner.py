"""Vera: rebuild the 2^20 (part b) cells of the coupling status grids from build's saved tables: g and the copy's
held-out loss vs the owner's (true key), my own forward pass."""
import json
import torch
from vera_model import VeraGPT, windows_from
from vera_table import make_logits, heldout_loss, keyed_table
torch.set_num_threads(2)
VAL = "/Users/esben/work/theory-1203-rotation-key/swarm-theory-1203-rotation-key/data/val.bin"
ATT = "../../kran-research/projects/embedding-key-relearning/data/attacks"
H = windows_from(VAL, 2048, start=4884300 // 2)
out = {}
for s in (1, 2, 3):
    md = f"../models/coupling_d128_s{s}"
    sd = torch.load(f"{md}/model.pt", map_location="cpu", weights_only=False)
    key = torch.load(f"{md}/key.pt", map_location="cpu", weights_only=False)
    m = VeraGPT(sd, gelu="tanh", rope="half"); fl = make_logits(m)
    E, K = m.sd["E"], keyed_table(sd, key)
    LE, LK = heldout_loss(fl, H, E), heldout_loss(fl, H, K)
    th = torch.load(f"{ATT}/coupling_s{s}/table/theta_main_b.pt", map_location="cpu", weights_only=False)["theta_picked"]
    bj = json.load(open(f"{ATT}/coupling_s{s}/table/attack_main_b.json"))
    bg = {c["N"]: c["gap_closed"] for c in bj["cells"]}
    for k, v in th.items():
        N = int(k.split("_")[-1]); L = heldout_loss(fl, H, v["T"].float())
        out[f"s{s}_{N}"] = dict(g=(LE - L) / (LE - LK), build_g=bg.get(N), L_copy=L, L_owner=LK, copy_minus_owner=L - LK)
        print(s, N, json.dumps(out[f"s{s}_{N}"]), flush=True)
json.dump(out, open("vera_rebuild_owner.json", "w"), indent=1)
