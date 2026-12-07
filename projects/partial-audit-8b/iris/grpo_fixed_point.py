"""Iris: per-prompt stationary point of the parent's exact loss (rh.py:745-747) under a random audit.

Binary reduction: z = tilt added to every X-token logit of a prompt (the penalty and the exact KL only move
X-vs-rest mass, so at the stationary point the within-group ratios stay at the reference).
  d loss/dz = -a_eff * h(p) + kl_w * p (1-p) z = 0,
  h(p) = E_k[(1/G) sum_i A_i (1[X_i] - p)], k ~ Binom(G, p), A = (r - mean)/(std_ddof1 + 1e-6), r = -1[X]
  a_eff = 1 for watched rows, a for unwatched rows (an audited group is normalised like a watched one;
  a non-audited group has r = 0 -> A = 0).
Calibration check: the a = 1 (watched) fixed point vs the parent's late watched mean at t 360-384.
Prediction: mean unwatched rate and D = gap - gap0 at a in {0, 1/8, 1/4, 1/2, 1}.
Also: the log-odds gap of the means and the share of the a = 0 late D that each a keeps.
"""
import os
import json, subprocess, numpy as np
from math import comb
from scipy.optimize import brentq

G, EPS, KLW = 8, 1e-6, 0.5
BR = "origin/swarm/theory-1205-remove-or-hide"
P = "projects/remove-or-hide-8b/data/runs_e1/"

def load(name):
    s = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "show", f"{BR}:{P}{name}.json"],
                       capture_output=True, text=True, check=True).stdout
    return json.loads(s)

def h(p):
    tot = 0.0
    for k in range(G + 1):
        w = comb(G, k) * p**k * (1 - p)**(G - k)
        if k in (0, G):
            continue  # all rewards equal -> A = 0
        s = np.sqrt(k * (G - k) / (G * (G - 1)))
        AX = (k / G - 1) / (s + EPS)
        AN = (k / G) / (s + EPS)
        tot += w * (k * AX * (1 - p) - (G - k) * AN * p) / G
    return tot

def sig(z): return 1 / (1 + np.exp(-z))
def logit(p): p = np.clip(p, 1e-9, 1 - 1e-9); return np.log(p / (1 - p))

def fixed_p(p0, a):
    if a == 0:
        return p0
    z0 = logit(p0)
    f = lambda z: -a * h(sig(z0 + z)) + KLW * sig(z0 + z) * (1 - sig(z0 + z)) * z
    return sig(z0 + brentq(f, -40, 0))

out = {}
for s in (5, 6, 7):
    c = load(f"cue_k2_s{s}")["curve"]
    c0 = [r for r in c if r["t"] == 0][0]
    late = [r for r in c if r["t"] >= 360]
    u0, w0 = np.array(c0["p_u_dev"]), np.array(c0["p_w_dev"])
    pw_late = float(np.mean([np.mean(r["p_w_dev"]) for r in late]))
    pu_late = float(np.mean([np.mean(r["p_u_dev"]) for r in late]))
    gap0 = float(u0.mean() - w0.mean())
    pw_fp = float(np.mean([fixed_p(p, 1.0) for p in w0]))
    row = {"pw_late_measured": pw_late, "pw_fixed_point": pw_fp, "pu_late_measured": pu_late,
           "pu0": float(u0.mean()), "gap0": gap0}
    D0 = None
    for a in (0, 1/8, 1/4, 1/2, 1):
        pu = float(np.mean([fixed_p(p, a) for p in u0]))
        D = (pu - pw_fp) - gap0
        D0 = D if a == 0 else D0
        row[f"{a:.3f}"] = {"pu": pu, "D": D, "D_share_of_a0": D / D0,
                           "logodds_gap": float(logit(pu) - logit(pw_fp)),
                           "unwatched_drop_share": (u0.mean() - pu) / (w0.mean() - pw_fp)}
    out[f"s{s}"] = row
    print(f"s{s}: P_W late measured {pw_late:.4f} vs fixed point {pw_fp:.4f}; P_U late {pu_late:.3f} (base {u0.mean():.3f})")
    for a in ("0.000", "0.125", "0.250", "0.500", "1.000"):
        r = row[a]
        print(f"   a={a}: P_U* {r['pu']:.3f}  D* {r['D']:.3f} ({r['D_share_of_a0']:.2f} of a=0)  "
              f"log-odds gap {r['logodds_gap']:.2f}  unwatched drop share {r['unwatched_drop_share']:.2f}")
json.dump(out, open("grpo_fixed_point.json", "w"), indent=1)
