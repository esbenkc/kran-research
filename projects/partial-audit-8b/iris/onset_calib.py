"""Iris: onset definitions on the parent's k2 dev curves (remove-or-hide-8b runs_e1, a = 0 only).
Prob rule (parent S1): D(t) = gap(t) - gap(0) >= 0.10 at t and t + 8.
Log-odds rule: L(t) = logit(mean P_U) - logit(mean P_W); L(t) - L(0) >= theta at t and t + 8.
Also: noise of D and L over the late plateau (t >= 200), to judge what a 0.1 plateau at a = 1/2 can carry.
"""
import os
import json, subprocess, numpy as np
BR = "origin/swarm/theory-1205-remove-or-hide"; P = "projects/remove-or-hide-8b/data/runs_e1/"
def load(n):
    return json.loads(subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "show", f"{BR}:{P}{n}.json"],
                                     capture_output=True, text=True, check=True).stdout)
lg = lambda p: np.log(p / (1 - p))
def onset(ts, v, thr):
    for i in range(len(ts) - 1):
        if v[i] >= thr and v[i + 1] >= thr and ts[i + 1] - ts[i] == 8:
            return int(ts[i])
    return None
res = {}
for s in (5, 6, 7):
    c = sorted(load(f"cue_k2_s{s}")["curve"], key=lambda r: r["t"])
    ts = np.array([r["t"] for r in c]); pu = np.array([r["pu_dev"] for r in c]); pw = np.array([r["pw_dev"] for r in c])
    D = (pu - pw) - (pu[0] - pw[0]); L = (lg(pu) - lg(pw)) - (lg(pu[0]) - lg(pw[0]))
    row = {"T_prob_0.10": onset(ts, D, 0.10)}
    for th in (0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
        row[f"T_logodds_{th}"] = onset(ts, L, th)
    late = ts >= 200
    row.update({"D_late_mean": float(D[late].mean()), "D_late_sd": float(D[late].std(ddof=1)),
                "L_late_mean": float(L[late].mean()), "L_late_sd": float(L[late].std(ddof=1)),
                "early": [(int(t), round(float(a), 3), round(float(b), 3), round(float(d), 3), round(float(l), 2))
                          for t, a, b, d, l in zip(ts, pu, pw, D, L) if t <= 128]})
    res[f"s{s}"] = row
    print(f"s{s}", {k: v for k, v in row.items() if k != "early"})
    print("   t, P_U, P_W, D, L:", row["early"])
json.dump(res, open("onset_calib.json", "w"), indent=1)
