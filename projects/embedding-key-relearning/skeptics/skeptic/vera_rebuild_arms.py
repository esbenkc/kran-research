"""Vera: rebuild lemma-arm cells (rotation, secret-table keys) from build's saved tables with my own forward pass.
Usage: vera_rebuild_arms.py rot_s1 rot_s2 ...   (model dir from build's attack JSON; F from my own forecast code)."""
import json, sys
import torch
from vera_model import VeraGPT, windows_from
from vera_table import make_logits, heldout_loss, keyed_table
from vera_score import n_star
from vera_forecast import setup, F_of

torch.set_num_threads(2)
VAL = "/Users/esben/work/theory-1203-rotation-key/swarm-theory-1203-rotation-key/data/val.bin"
ATT = "../../kran-research/projects/embedding-key-relearning/data/attacks"
H = windows_from(VAL, 2048, start=4884300 // 2)
pool, f = setup(VAL)
try:
    out = json.load(open("vera_rebuild_arms.json"))
except FileNotFoundError:
    out = {}
for arm in sys.argv[1:]:
    bj = json.load(open(f"{ATT}/{arm}/table/attack_main_a.json"))
    md = bj["model_dir"]
    sd = torch.load(f"{md}/model.pt", map_location="cpu", weights_only=False)
    key = torch.load(f"{md}/key.pt", map_location="cpu", weights_only=False)
    m = VeraGPT(sd, gelu="tanh", rope="half")
    fl = make_logits(m)
    E, K = m.sd["E"], keyed_table(sd, key)
    LE, LK = heldout_loss(fl, H, E), heldout_loss(fl, H, K)
    F, _ = F_of(pool, f, LE - LK)
    th = torch.load(f"{ATT}/{arm}/table/theta_main_a.pt", map_location="cpu", weights_only=False)["theta_picked"]
    bg = {c["N"]: c["gap_closed"] for c in bj["cells"]}
    cells = []
    for k, v in sorted(th.items(), key=lambda kv: int(kv[0].split("_")[-1])):
        N = int(k.split("_")[-1])
        if N < 32768:
            continue
        cells.append((N, (LE - heldout_loss(fl, H, v["T"].float())) / (LE - LK)))
    ns = n_star(cells)
    worst = max(abs(g - bg[N]) for N, g in cells)
    out[arm] = dict(model_dir=md, Delta=LE - LK, F=F, cells=cells, max_abs_diff_vs_build=worst, Nstar=ns, ratio=ns / F)
    print(arm, f"Delta {LE - LK:.4f} F {F} N* {ns:,.0f} N*/F {ns / F:.3f} max|dg| {worst:.1e}", flush=True)
    json.dump(out, open("vera_rebuild_arms.json", "w"), indent=1)
