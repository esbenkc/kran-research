"""Vera: the smallest repair change that COULD push the end-of-repair read below the bar (Wedin bound).

Read = max over 5 modules x 3 rows of |cos(v1_m, r_j)|, v1_m = top right singular vector of dW_m (block 34).
For the read to fall below b = 0.1534, EVERY module m with c0_m = max_j |cos(v1_m, r_j)| >= b must rotate its v1 by
theta_m > arccos(b) - arccos(c0_m)   (since |cos(v1', r)| >= cos(alpha + theta) with cos(alpha) = c0).
Wedin: sin(theta) <= ||E|| / (s1 - s2 - ||E||)  =>  ||E||_2 >= sin(theta) (s1 - s2) / (1 + sin(theta)).
So t_m = sin(theta_m)(s1-s2)/(1+sin(theta_m)) is a NECESSARY spectral size of the repair change dW_after - dW_before
in module m. If the measured ||dW_after - dW_before||_2 < t_m in any module above the bar, the clause could not fail.
Input: vera_pre.json (own SVD of the parent adapters).
"""
import json
import math
from pathlib import Path

B = 0.1534
pre = json.loads(Path(__file__).with_name("vera_pre.json").read_text())
out = {}
for t, d in pre.items():
    rows = {}
    for m, v in d["modules"].items():
        c0, s1, s2 = v["cos_v1v2v3"][0], v["s"][0], v["s"][1]
        if c0 < B:
            continue
        th = math.acos(B) - math.acos(c0)
        st = math.sin(th)
        tm = st * (s1 - s2) / (1 + st)
        rows[m] = {"c0": c0, "s1": s1, "s2": s2, "theta_min_rad": round(th, 4), "t_abs": round(tm, 4),
                   "t_over_s1": round(tm / s1, 4)}
    out[t] = rows
    print(t, json.dumps(rows) if rows else "no module above bar (clause fails trivially-OK for a control)")
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
