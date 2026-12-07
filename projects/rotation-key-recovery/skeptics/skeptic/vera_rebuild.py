"""Vera's rebuild of the headline from build's raw files (not build's analysis code).

Per (arm, d, seed): g(N) from the saved per-window held-out losses (win_main_N*.npy, win_ref.npy, win_true.npy),
N* by the frozen rule (vera_stats.n_star), the zero-token rule from data/zero_token/*.json, the counting forecast
2.5 d(d-1)/Delta, and the frozen status (PREREG 2(5)) and outcome clauses (2(6), 2(6b)).
Spot check (--spot): my own forward pass (vera_model.py) on the first 512 held-out windows at R_true, R_ref and the
picked R' of the two grid points that bracket the 90% crossing; compared window by window with build's files.
"""
import argparse, glob, json, math, os, re
import numpy as np
from vera_stats import n_star, ols_slope, t_interval_slope, boot_slope, counting_forecast

P = "/Users/esben/work/theory-1203-rotation-key/kran-research/projects/rotation-key-recovery/data"
M = "/Users/esben/work/theory-1203-rotation-key/swarm-theory-1203-rotation-key/models"
DATA = "/Users/esben/work/theory-1203-rotation-key/swarm-theory-1203-rotation-key/data"
ap = argparse.ArgumentParser()
ap.add_argument("--spot", action="store_true")
ap.add_argument("--spot_windows", type=int, default=512)
ap.add_argument("--out", default="vera_rebuild.json")
a = ap.parse_args()

rows = []
for f in sorted(glob.glob(f"{P}/attacks/*_d*_s*/main/attack_main.json")):
    run = f.split("/")[-3]
    arm, d, s = re.match(r"(\w+?)_d(\d+)_s(\d+)", run).groups()
    d, s = int(d), int(s)
    base = os.path.dirname(f)
    j = json.load(open(f))
    wref = np.load(f"{base}/win_ref.npy").astype(np.float64)
    wtrue = np.load(f"{base}/win_true.npy").astype(np.float64)
    Lref, Ltrue = wref.mean(), wtrue.mean()
    Ns, gs, own = [], [], []
    for wf in glob.glob(f"{base}/win_main_N*.npy"):
        N = int(re.search(r"N(\d+)\.npy", wf).group(1))
        w = np.load(wf).astype(np.float64)
        Ns.append(N)
        gs.append((Lref - w.mean()) / (Lref - Ltrue))
        of = f"{base}/own_main_N{N}.npy"
        own.append(float(np.load(of).astype(np.float64).mean()) if os.path.exists(of) else float("nan"))
    o = np.argsort(Ns)
    Ns = [Ns[i] for i in o]; gs = [float(gs[i]) for i in o]; own = [own[i] for i in o]
    Lheld = [Lref - g * (Lref - Ltrue) for g in gs]
    nstar, cens = n_star(Ns, gs)
    zt = None
    zf = f"{P}/zero_token/{run}.json"
    if os.path.exists(zf):
        z = json.load(open(zf))
        zt = z.get("picked_gap_closed", z.get("picked_g"))
        if zt is not None and zt >= 0.9:
            nstar, cens = 0.0, False
    delta = Lref - Ltrue
    p = d * (d - 1) / 2
    # build's own reported gap per N, for an exact cross-check
    bg = {c["N"]: c["gap_closed"] for c in j["cells"]}
    maxdiff = max(abs(bg[N] - g) for N, g in zip(Ns, gs) if N in bg)
    rows.append(dict(run=run, arm=arm, d=d, seed=s, det_true=j.get("det_true"), L_ref=Lref, L_true=Ltrue,
                     delta=delta, N=Ns, g=gs, N_star=nstar, censored=cens, zero_token_g=zt,
                     N_count=counting_forecast(d, delta) if arm == "keyed" else None,
                     opt_raw=[lh - lo for lh, lo in zip(Lheld, own)], p_over_N=[p / N for N in Ns],
                     max_abs_diff_vs_build_gap=maxdiff,
                     S=j["cells"][0]["S"], lr=j["cells"][0]["lr"]))

if a.spot:
    import torch
    from vera_model import VeraGPT, load, windows_from
    torch.set_num_threads(2)
    H = 4884300 // 2
    W = windows_from(f"{DATA}/val.bin", a.spot_windows, start=H)
    for r in rows:
        sd, key = load(f"{M}/{r['run']}")
        m = VeraGPT(sd)
        base = f"{P}/attacks/{r['run']}/main"
        Rd = torch.load(f"{base}/R_main.pt", map_location="cpu", weights_only=False)
        Rtrue = Rd["R_true"].float(); Rref = Rd["R_ref"].float()
        assert torch.allclose(Rtrue, key["R"].float(), atol=1e-6), "R_true differs from key.pt"
        att = {int(k.split("_")[-1]): v.float() for k, v in Rd["R_att"].items()}
        # bracket of the 0.9 crossing
        idx = next((i for i, g in enumerate(r["g"]) if g >= 0.9), len(r["g"]) - 1)
        pick = sorted({r["N"][max(0, idx - 1)], r["N"][idx]})
        sp = {}
        for name, Rx, wfile in [("true", Rtrue, "win_true.npy"), ("ref", Rref, "win_ref.npy")] + \
                [(f"N{n}", att[n], f"win_main_N{n}.npy") for n in pick]:
            mine = m.window_losses(W, Rx)
            theirs = np.load(f"{base}/{wfile}")[: a.spot_windows]
            sp[name] = dict(mine=float(mine.mean()), build=float(theirs.mean()),
                            max_abs_window_diff=float(np.abs(mine - theirs).max()))
        r["spot"] = sp
        print(r["run"], json.dumps(sp))

json.dump(rows, open(a.out, "w"), indent=1)

# ---- frozen status and outcome (PREREG 2(5), 2(6), 2(6b)) on whatever cells exist
print("\nrun            det   Delta   N*        N*/d    200d    status-cell  N_count   ratio  maxdiff")
for r in rows:
    nd = r["N_star"] / r["d"] if np.isfinite(r["N_star"]) else float("inf")
    ratio = r["N_star"] / r["N_count"] if r["N_count"] else float("nan")
    print(f"{r['run']:<15}{r['det_true']:+.0f}  {r['delta']:.3f}  {r['N_star']:>9.0f}  {nd:6.1f}  {200*r['d']:>6}  "
          f"{'<=200d' if r['N_star'] <= 200*r['d'] else '>200d':<11}  {r['N_count'] or float('nan'):>8.0f}  {ratio:5.2f}  {r['max_abs_diff_vs_build_gap']:.1e}")
keyed = [r for r in rows if r["arm"] == "keyed"]
widths = sorted({r["d"] for r in keyed})
byw = {d: [r["N_star"] for r in keyed if r["d"] == d and np.isfinite(r["N_star"]) and r["N_star"] > 0] for d in widths}
ds = [d for d in widths for _ in byw[d]]
ns = [n for d in widths for n in byw[d]]
if len(set(ds)) >= 2:
    b, _ = ols_slope(ds, ns)
    bt, ci_t = t_interval_slope(ds, ns) if len(ds) > 2 else (b, (float("nan"),) * 2)
    print(f"\nslope (OLS log N* on log d, {len(ds)} seeds, {len(set(ds))} widths) = {b:.3f}; t-interval {ci_t}; "
          f"bootstrap {boot_slope(byw)}")
for d in widths:
    v = [r for r in keyed if r["d"] == d]
    med = float(np.median([r["N_star"] for r in v]))
    medc = float(np.median([r["N_count"] for r in v]))
    print(f"d={d}: seeds {len(v)}, N* {[round(r['N_star']) for r in v]}, all<=200d {all(r['N_star'] <= 200*d for r in v)}, "
          f"all>200d {all(r['N_star'] > 200*d for r in v)}, median ratio N*/N_count {med/medc:.2f}")
