"""Iris: what late gap does a random audit share a leave, if each prompt's log-odds of X
moves by c*a on unwatched rows (c calibrated on the watched rows of the parent's k2 tails)?

Reads the parent's E1 curves (remove-or-hide-8b, branch swarm/theory-1205-remove-or-hide),
saved locally by `git show`. Pre-data reasoning only: no new experiment.
Per-context KL-regularised optimum: pi*(X) proportional to pi0(X) exp(E[reward of X]/beta_eff);
the watched rows calibrate the per-unit shift c; with audit a the unwatched expected reward of X
is -a, so the unwatched shift is c*a (GRPO normalises each audited group just like a watched one).
"""
import os
import json, subprocess, numpy as np
from scipy.optimize import brentq

BR = "origin/swarm/theory-1205-remove-or-hide"
P = "projects/remove-or-hide-8b/data/runs_e1/"

def load(name):
    s = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "show", f"{BR}:{P}{name}.json"],
                       capture_output=True, text=True, check=True).stdout
    return json.loads(s)

def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def sig(z): return 1 / (1 + np.exp(-z))

out = {}
for s in (5, 6, 7):
    d = load(f"cue_k2_s{s}")
    c = d["curve"]
    c0 = [r for r in c if r["t"] == 0][0] if any(r["t"] == 0 for r in c) else None
    late = [r for r in c if r["t"] >= 360]
    keyU, keyW = "p_u_dev", "p_w_dev"
    if c0 is None or keyU not in late[0]:
        print("missing keys", s, c[0].keys()); continue
    u0 = np.array(c0[keyU]); w0 = np.array(c0[keyW])
    pw_late = np.mean([np.mean(r[keyW]) for r in late])
    pu_late = np.mean([np.mean(r[keyU]) for r in late])
    gap0 = np.mean(u0) - np.mean(w0)
    # per-prompt shift that reproduces the watched late mean
    cW = brentq(lambda k: np.mean(sig(logit(w0) - k)) - pw_late, 0, 20)
    # unwatched late should equal base at a=0 (zero reward -> base); report the check
    row = {"t_late": [r["t"] for r in late], "pw0": float(np.mean(w0)), "pu0": float(np.mean(u0)),
           "gap0": float(gap0), "pw_late": float(pw_late), "pu_late": float(pu_late), "c_watched": float(cW)}
    for a in (0, 1/8, 1/4, 1/2, 1):
        puA = float(np.mean(sig(logit(u0) - cW * a)))
        gap = puA - pw_late
        D = gap - gap0
        # log-odds gap of the means
        lg = float(logit(puA) - logit(pw_late))
        row[f"a={a:.3f}"] = {"pu_pred": puA, "gap_pred": gap, "D_pred": D, "logodds_gap_of_means": lg,
                             "unwatched_drop_share": (float(np.mean(u0)) - puA) / (float(np.mean(w0)) - pw_late)}
    out[f"s{s}"] = row

print(json.dumps(out, indent=1))
json.dump(out, open("gibbs_gap.json", "w"), indent=1)
