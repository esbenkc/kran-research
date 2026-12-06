"""SELECTION RULE v2 (room post #36693, frozen before any calibration run), applied mechanically.
Reads data/calib/d<d>/attack_calib.json for every width present; writes data/calib/selection.json.
  g(lr, S) = mean over the calibration N of held-out g (1 restart, det matched).
  (1) lr*(d) = argmax_lr g(lr, 2000); ties within 0.01 -> the smaller lr.
  (2) S(d)   = smallest S with g(lr*, S) >= g(lr*, 2000) - 0.02.
  (3) S(d) = 2000 stays 2000 (the frozen 2xS check then decides convergence).
"""
import json, os, glob

HERE = os.path.dirname(os.path.abspath(__file__))
CAL = os.path.join(os.path.dirname(HERE), "data", "calib")
out = {}
for p in sorted(glob.glob(os.path.join(CAL, "d*", "attack_calib.json"))):
    r = json.load(open(p))
    d = r["d"]
    tab = {}
    for c in r["cells"]:
        tab.setdefault((c["lr"], c["S"]), []).append(c["gap_closed"])
    # a diverged cell (NaN key) has no g: it counts as -inf, so its (lr, S) loses (room post before the d512 result)
    g = {k: (sum(v) / len(v) if all(x == x for x in v) else float("-inf")) for k, v in tab.items()}
    lrs = sorted({k[0] for k in g}); Ss = sorted({k[1] for k in g}); Smax = max(Ss)
    best = max(g[(lr, Smax)] for lr in lrs)
    lr_star = min(lr for lr in lrs if g[(lr, Smax)] >= best - 0.01)
    target = g[(lr_star, Smax)] - 0.02
    S_star = min(S for S in Ss if g[(lr_star, S)] >= target)
    out[str(d)] = {"lr_star": lr_star, "S": S_star, "g_table": {f"lr={k[0]:g},S={k[1]}": v for k, v in sorted(g.items())},
                   "per_N": {f"lr={c['lr']:g},S={c['S']},N={c['N']}": c["gap_closed"] for c in r["cells"]},
                   "diverged": [f"lr={x['lr']:g},S={x['S']},N={x['N']}" for x in r["restarts"] if x.get("finite") is False],
                   "L_ref": r["L_ref"], "L_true": r["L_true"], "attack_sec": r["attack_sec"]}
    print(d, "lr*", lr_star, "S", S_star, {f"{k[0]:g}/{k[1]}": round(v, 3) for k, v in sorted(g.items())})
json.dump(out, open(os.path.join(CAL, "selection.json"), "w"), indent=1)
