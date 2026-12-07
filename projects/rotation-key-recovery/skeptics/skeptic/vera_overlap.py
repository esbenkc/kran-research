"""Vera: key overlap rho = tr(R'^T R)/d (also max over the LayerNorm mirror HR) and nearest-neighbour token
identification: share of tokens t whose R'e_t is closest (inner product) to R e_t among all 4096 rows, uniform and
held-out-frequency weighted. Reads R_main.pt and model.pt E only."""
import glob, json, re, numpy as np, torch
P = "/Users/esben/work/theory-1203-rotation-key/kran-research/projects/rotation-key-recovery/data"
M = "/Users/esben/work/theory-1203-rotation-key/swarm-theory-1203-rotation-key/models"
D = "/Users/esben/work/theory-1203-rotation-key/swarm-theory-1203-rotation-key/data"
H = 4884300 // 2
va = np.fromfile(f"{D}/val.bin", dtype=np.uint16).astype(np.int64)[H:H + 262144]
freq = np.bincount(va, minlength=4096).astype(np.float64); freq /= freq.sum()
out = {}
for f in sorted(glob.glob(f"{P}/attacks/*_d*_s*/main/R_main.pt")):
    run = f.split("/")[-3]
    d = int(re.search(r"_d(\d+)_", run).group(1))
    Rd = torch.load(f, map_location="cpu", weights_only=False)
    R = Rd["R_true"].double()
    E = torch.load(f"{M}/{run}/model.pt", map_location="cpu", weights_only=False)["E"].double()
    u = torch.ones(d, 1, dtype=torch.float64) / d ** 0.5
    Hm = torch.eye(d, dtype=torch.float64) - 2 * u @ u.T
    X = E @ R.T  # true inputs
    rows = []
    for k, Rp in Rd["R_att"].items():
        N = int(k.split("_")[-1]); Rp = Rp.double()
        rho = float(torch.trace(Rp.T @ R) / d); rhoH = float(torch.trace(Rp.T @ Hm @ R) / d)
        Y = E @ Rp.T
        nn = (Y @ X.T).argmax(1).numpy()
        hit = nn == np.arange(4096)
        rows.append(dict(N=N, rho=rho, rho_mirror=max(rho, rhoH), nn_uniform=float(hit.mean()), nn_freq=float((hit * freq).sum())))
    rows.sort(key=lambda r: r["N"])
    out[run] = dict(d=d, rho_star_theory=float(np.sqrt(2 * np.log(4096) / d)), rows=rows)
    print(run, "rho* =", round(out[run]["rho_star_theory"], 3))
    for r in rows:
        if r["N"] >= 1024: print("  ", r["N"], {k: round(v, 3) for k, v in r.items() if k != "N"})
json.dump(out, open("vera_overlap.json", "w"), indent=1)
