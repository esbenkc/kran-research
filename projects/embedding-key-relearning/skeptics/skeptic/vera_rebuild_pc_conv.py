"""Vera: rebuild the positive controls (end g from build's saved tables; start g with my own noise draw at the frozen
sigma = 2 x RMS of K(E)) and the CRN convergence cells (2x tables) of coupling s1, with my own forward pass."""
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


def tables(path):
    th = torch.load(path, map_location="cpu", weights_only=False)
    tp = th["theta_picked"] if isinstance(th, dict) and "theta_picked" in th else th
    return {k: v["T"].float() for k, v in tp.items()}


for s in (1, 2, 3):
    md = f"../models/coupling_d128_s{s}"
    sd = torch.load(f"{md}/model.pt", map_location="cpu", weights_only=False)
    key = torch.load(f"{md}/key.pt", map_location="cpu", weights_only=False)
    m = VeraGPT(sd, gelu="tanh", rope="half")
    fl = make_logits(m)
    E, K = m.sd["E"], keyed_table(sd, key)
    LE, LK = heldout_loss(fl, H, E), heldout_loss(fl, H, K)
    g = lambda T: (LE - heldout_loss(fl, H, T)) / (LE - LK)
    gen = torch.Generator().manual_seed(777 + s)
    start = K + 2.0 * K.pow(2).mean().sqrt() * torch.randn(K.shape, generator=gen)
    pc_dir = "table_pc_P10" if s == 1 else "table_pc"
    pcs = {k: g(T) for k, T in tables(f"{ATT}/coupling_s{s}/{pc_dir}/theta_pc.pt").items()}
    r = dict(g_start_my_draw=g(start), pc_end_from_build_tables=pcs)
    if s == 1:
        conv = {k: g(T) for k, T in tables(f"{ATT}/coupling_s1/table_conv/theta_conv_131072_262144.pt").items()}
        r["conv_2x_from_build_tables"] = conv
        cells = sorted((int(k.split("_")[-1]), v) for k, v in conv.items())
        r["Nstar_2x"] = n_star(cells)
        r["ratio_vs_1x_171714"] = r["Nstar_2x"] / 171713.98606505257
    out[s] = r
    print(s, json.dumps(r), flush=True)
json.dump(out, open("vera_rebuild_pc_conv.json", "w"), indent=1)
