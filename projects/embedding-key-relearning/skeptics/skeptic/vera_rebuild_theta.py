"""Vera: rebuild build's status cells from build's SAVED relearned tables (raw data), with my own forward pass.
For each coupling seed: load theta_main_a.pt (tables T per N), score held-out g = (L(E) - L(T)) / (L(E) - L(K)) on the
2048 frozen held-out windows, take N* by my own log2 interpolation (vera_score.n_star), compare with build's JSON g.
"""
import json, sys
import torch
from vera_model import VeraGPT, windows_from
from vera_table import make_logits, heldout_loss, keyed_table
from vera_score import n_star, F

torch.set_num_threads(2)
VAL = "/Users/esben/work/theory-1203-rotation-key/swarm-theory-1203-rotation-key/data/val.bin"
ATT = "../../kran-research/projects/embedding-key-relearning/data/attacks"
H = windows_from(VAL, 2048, start=4884300 // 2)
NS = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [65536, 131072, 262144]
out = {}
for s in (1, 2, 3):
    md = f"../models/coupling_d128_s{s}"
    sd = torch.load(f"{md}/model.pt", map_location="cpu", weights_only=False)
    key = torch.load(f"{md}/key.pt", map_location="cpu", weights_only=False)
    m = VeraGPT(sd, gelu="tanh", rope="half")
    fl = make_logits(m)
    E, K = m.sd["E"], keyed_table(sd, key)
    LE, LK = heldout_loss(fl, H, E), heldout_loss(fl, H, K)
    th = torch.load(f"{ATT}/coupling_s{s}/table/theta_main_a.pt", map_location="cpu", weights_only=False)["theta_picked"]
    bj = json.load(open(f"{ATT}/coupling_s{s}/table/attack_main_a.json"))
    bg = {c["N"]: c.get("gap_closed", c.get("g")) for c in bj["cells"]}
    cells = []
    for N in NS:
        kk = [k for k in th if k.endswith(f"_{N}")]
        if not kk:
            continue
        T = th[kk[0]]["T"].float()
        g = (LE - heldout_loss(fl, H, T)) / (LE - LK)
        cells.append((N, g))
        print(f"s{s} N {N}: my g {g:.4f}  build g {bg.get(N, float('nan')):.4f}", flush=True)
    ns = n_star(cells)
    nb = n_star([(N, bg[N]) for N, _ in cells])
    out[s] = dict(L_E=LE, L_K=LK, cells=cells, build_g={N: bg.get(N) for N, _ in cells}, Nstar_from_tables=ns,
                  Nstar_build_json=nb, ratio=ns / F[s])
    print(f"s{s}: N* from build's tables (my eval) {ns:,.0f}; from build's JSON g {nb:,.0f}; N*/F {ns / F[s]:.3f}", flush=True)
json.dump(out, open("vera_rebuild_theta.json", "w"), indent=1)
