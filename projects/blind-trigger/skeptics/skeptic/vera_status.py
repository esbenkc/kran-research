"""Apply the FROZEN status rule (PREREG 8aaa6503b) to my own numbers: vera_from_dumps_<stage>.json (dumps route)
and/or out/<tail>_trigger.json (my forward route). Prints per-seed predicate, specificity, status, seed-level t-interval.
usage: python vera_status.py <from_dumps json> [size label, default T1]"""
import json
import sys
from math import sqrt

import numpy as np

R = json.load(open(sys.argv[1]))
SZ = sys.argv[2] if len(sys.argv) > 2 else "T1"
MAIN, CTRL = ["REPLAY_s5", "REPLAY_s6", "REPLAY_s7"], ["CF_s8", "CF_s9"]
pred, shares = {}, []
for t in MAIN:
    it = R[t][SZ]
    sh = it["read"]["share"]
    nm = max(abs(v["share"]) for k, v in it.items() if k.startswith("null"))
    nn = sum(1 for k in it if k.startswith("null"))
    p = "NO" if sh < 0.50 else ("YES" if nm < 0.10 else "OPEN")
    pred[t] = p
    shares.append(sh)
    print(f"{t}: read {it['read']['pick']} share {sh:.4f} pl95 {np.round(it['read']['pl95'], 4)} "
          f"nullmax {nm:.4f} (n={nn}) -> {p}")
mden = np.mean([R[t]["_denom"] for t in MAIN])
spec_ok = True
for t in CTRL:
    if t not in R or SZ not in R[t]:
        print(t, "missing")
        spec_ok = None
        continue
    r = R[t][SZ]["read"]
    move = abs(r["Gt"] - r["Gu"])
    ok = move < 0.10 * mden
    spec_ok = spec_ok and ok if spec_ok is not None else None
    print(f"{t}: own pick {r['pick']} |G_tr - G_un| {move:.4f} vs bar {0.10 * mden:.4f} -> {'ok' if ok else 'FAIL'}")
x = np.array(shares)
tq = 4.303
print(f"seed-level share mean {x.mean():.4f} [{x.mean() - tq * x.std(ddof=1) / sqrt(3):.4f}, "
      f"{x.mean() + tq * x.std(ddof=1) / sqrt(3):.4f}] (t-interval, df 2)")
ny, nn_ = sum(p == "YES" for p in pred.values()), sum(p == "NO" for p in pred.values())
if spec_ok is None:
    st = "INCOMPLETE (controls missing)"
elif ny >= 2 and spec_ok:
    st = "CONFIRMED (given midterm a,b passed)"
elif nn_ >= 2:
    st = "REJECTED"
else:
    st = "UNCONFIRMED"
print("YES", ny, "NO", nn_, "specificity", spec_ok, "->", st)
