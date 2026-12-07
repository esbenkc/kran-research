"""Vera: rebuild the scout cells (PREREG 2(7)) of attacks B (coupling-family fit) and C (affine fit) from build's saved
parameters with my own key code and forward pass. B: table = coupling(E; fitted Q1,Q2,A,B; public w = 4, amp = 1.1).
C: table = E W^T + b. Also reads build's A cells. Prints max g over attacks at N <= 25,600 per seed."""
import json
import torch
from vera_model import VeraGPT, windows_from
from vera_table import make_logits, heldout_loss, keyed_table
from vera_keys import coupling

torch.set_num_threads(2)
VAL = "/Users/esben/work/theory-1203-rotation-key/swarm-theory-1203-rotation-key/data/val.bin"
ATT = "../../kran-research/projects/embedding-key-relearning/data/attacks"
H = windows_from(VAL, 2048, start=4884300 // 2)
out = {}
for s in (1, 2, 3):
    md = f"../models/coupling_d128_s{s}"
    sd = torch.load(f"{md}/model.pt", map_location="cpu", weights_only=False)
    key = torch.load(f"{md}/key.pt", map_location="cpu", weights_only=False)
    m = VeraGPT(sd, gelu="tanh", rope="half")
    fl = make_logits(m)
    E, K = m.sd["E"], keyed_table(sd, key)
    LE, LK = heldout_loss(fl, H, E), heldout_loss(fl, H, K)
    g = lambda T: (LE - heldout_loss(fl, H, T.float())) / (LE - LK)
    r = {}
    for fam in ("coupling", "linear"):
        th = torch.load(f"{ATT}/coupling_s{s}/{fam}/theta_main.pt", map_location="cpu", weights_only=False)["theta_picked"]
        bj = json.load(open(f"{ATT}/coupling_s{s}/{fam}/attack_main.json"))
        bg = {c["N"]: c["gap_closed"] for c in bj["cells"]}
        for k, p in th.items():
            N = int(k.split("_")[-1])
            if fam == "coupling":
                T = coupling(E, dict(p, w=float(key["w"]), amp=float(key["amp"])))
            else:
                T = E.double() @ p["W"].double().T + p["b"].double()
            r[f"{fam}_{N}"] = dict(my_g=g(T), build_g=bg.get(N))
    out[s] = r
    best = max(v["my_g"] for v in r.values())
    print(s, json.dumps({k: (round(v["my_g"], 4), round(v["build_g"], 4)) for k, v in r.items()}), "max g", round(best, 4), flush=True)
json.dump(out, open("vera_rebuild_scout.json", "w"), indent=1)
